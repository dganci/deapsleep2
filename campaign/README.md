# Running the campaign on the cluster

Start to finish. Follow it in order; each step says what it does and how to tell
it worked.

**The one rule of a cluster.** The machine you log into is shared by everyone.
You use it to copy files and to submit work. The work itself runs on other
machines, which you never log into: you ask for them with `sbatch` and they call
you back by writing files.

---

## What we are running

**A cell** is one problem, one algorithm, one method, and all the repeated runs
of that combination. One cell is one small job. The campaign is 12661 of them.

They are grouped into **phases**. Each phase is a plain text file, one line per
cell, in `campaign/manifest/`. Line 7 is job 7. Nothing else decides anything, so
if you want to know what the campaign will do, read those files.

| phase | cells | what it answers |
|---|---:|---|
| `bound` | 2784 | the 5 methods on 8 algorithms, on the standard 29 test functions |
| `constrained` | 3056 | the same, on problems with constraints |
| `multi` | 194 | the same, on two and three objectives, and on the five many-objective problems NSGA-III is there for |
| `ablation` | 480 | which of the three mechanisms the effect comes from |
| `rates` | 128 | how much you should drop, and whether to decrease it over time |
| `estimator` | 120 | what the bias correction is worth, where it is valid and where it is not |
| `reference` | 232 | the algorithms **without** any dropout at D = 50, the one dimension the bound phase does not run, to compare with the literature |
| `comparisons` | 5667 | the statistics, tables and figures, from the results above |

The `multi` phase is NSGA-II on the two- and three-objective problems and
**NSGA-III on five many-objective ones** - `dtlz1_m5`, `dtlz2_m5` at 5 objectives,
`dtlz1_m8`, `dtlz2_m8` at 8, `dtlz2_m10` at 10. Their populations are the ones
Table I of Deb and Jain pairs with those widths: 212, 156 and 276, against
reference-point lattices of 210, 156 and 275.

They were absent for a while, and the reason to add them is that below eight
objectives NSGA-II is competitive - so a package that implements the
reference-point method and never runs it has nothing to show for it. They cost 30
run cells and 25 comparisons, 55 of 12661.

**Cost**: about 4959 CPU hours. With 200 cells running at once that is about
25 hours of waiting; the phases below are submitted separately and each
carries its own `%200`, so a cluster that lets them run side by side finishes in
a fraction of it. The slowest single cell takes about 100 minutes.

Those figures come from a measurement, not a guess: `python
scripts/measure_throughput.py` times every algorithm at two dimensions and
prints what the slowest one implies for each phase. It is worth running once on
the cluster before submitting, because the time limits below are set from it -
a cell killed by the wall clock leaves a hole that only shows up hours later.

### Why these numbers and not others

Every number comes from the document that prescribes it, and different suites
prescribe different things. This is the part people get wrong.

| suite | runs | budget per run | records at |
|---|---:|---|---|
| CEC2017, no constraints | 51 | 10 000 × D | 14 points |
| CEC2017, with constraints | 25 | **20 000 × D** | 3 points |
| the older g-suite | 25 | 500 000 | 3 points |

D is the number of variables. "Budget" means how many times the algorithm is
allowed to evaluate a candidate solution - that is the currency here, not
seconds, because it does not depend on the machine.

Sources are in `BIBLIOGRAPHY.md`, one line each, with how thoroughly each was
checked. `python scripts/check_protocols.py` prints every number next to the one
the code actually uses.

---

## Step 1 - copy the code to the cluster

From your own machine:

```bash
rsync -av --exclude results --exclude .git \
    ~/Desktop/deapsleep/ user@login:~/deapsleep2/
```

The benchmark problems need data files from the competition organisers. They are
not part of the code - they are large and not ours to pass on. Copy the two
repositories across as well, once:

```bash
rsync -av ~/CEC2017 ~/CEC2017-BoundContrained user@login:~/
```

---

## Step 2 - prepare the list of jobs

```bash
ssh user@login
cd ~/deapsleep2
mkdir -p logs
python3 campaign/make_manifest.py --estimate
```

This only writes text files, so it is fine on the login node. `--estimate` prints
how many cells there are and roughly how long they will take.

`mkdir -p logs` is not optional. The cluster writes each job's output there, and
if the folder is missing the jobs fail before they start, with no explanation.

**Running only some of the algorithms.** If the allocation is smaller than the
campaign, write a manifest of the algorithms you want and submit that instead:

```bash
python3 campaign/make_manifest.py --hosts de cmaes lsrtde
```

The seeds are the ones the full campaign would have used - they are assigned
over the whole thing and only then filtered - so the half you run now and the
half you run later are still one experiment. Every step below takes
`MANIFEST_DIR=campaign/manifest/only-hosts-cmaes-de-lsrtde`; the details, and the four
phases that run a fixed set of algorithms, are in **COMMANDS.md § "Only some of
the algorithms"**.

---

## Step 3 - set everything up, once

```bash
sbatch campaign/00_setup.sbatch
```

This installs the software, puts the benchmark data in place, compiles the
competition C code, runs the tests, and finishes with two small real experiments.
It is submitted as a job rather than typed directly because installing compiles
things, and that is not what the login node is for.

Watch it:

```bash
squeue -u $USER          # is it running?
tail -f logs/setup_*.out # what is it doing?
```

**Do not go further until the last line says `setup complete`.** If it stops
earlier, the line above says what is missing.

### Step 3a - your own shell

The setup installs miniconda with `-b -p`, which does not touch `.bashrc`, so a
fresh login shell has no `conda` and no package. The sbatch scripts source it
themselves; everything you type on the login node from here on needs this first,
once per session:

```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate deapsleep2
```

Without it `python3 campaign/preflight.py` and the collecting steps run the
system interpreter, which has never heard of `deapsleep`.

---

## Step 3b - the preflight, which costs ten minutes and can save a day

```bash
python3 campaign/preflight.py --cells 2 --jobs 4
```

Setup proves the environment. This proves the *campaign*: it takes a couple of
cells out of every phase, runs them through the same commands `run.sbatch` runs
with the runs and the budget cut to seconds, compares them, and then collects and
draws from what they left.

It is the only check that puts the phases, the comparisons, `collect.py` and
`figures.py` in one line. Everything the real campaign produces is produced here,
in miniature, so a flag a phase does not accept, a comparison that writes no
table, or a host that ran and reaches no row all show up now rather than in
fourteen hours.

The last line says `preflight passed` or lists what to fix. **Do not submit the
phases until it passes.**

---

## Step 4 - submit the phases

```bash
PHASE=bound       sbatch --array=1-2784%200 --time=06:00:00 campaign/run.sbatch
PHASE=constrained sbatch --array=1-3056%200 --time=12:00:00 campaign/run.sbatch
PHASE=multi       sbatch --array=1-194%70   --time=12:00:00 campaign/run.sbatch
PHASE=ablation    sbatch --array=1-480%120  --time=04:00:00 campaign/run.sbatch
PHASE=rates       sbatch --array=1-128%64   --time=04:00:00 campaign/run.sbatch
PHASE=estimator   sbatch --array=1-120%120  --time=06:00:00 campaign/run.sbatch
PHASE=reference   sbatch --array=1-232%150  --time=24:00:00 campaign/run.sbatch
```

The re-evaluation of the GECCO paper has a manifest and a results folder for
each of its configurations and budgets:

```bash
for c in paper standard; do for p in gens fes; do
  python campaign/make_manifest.py --paper $c $p --out campaign/manifest/paper-$c-$p
  DEAPSLEEP_RESULTS=$HOME/deapsleep2-results-paper-$c-$p ./campaign/submit.sh paper --manifest campaign/manifest/paper-$c-$p --concurrent 60
done; done
```

Reading one of those lines:

- `PHASE=bound` - which file of cells to read.
- `--array=1-2784` - run lines 1 to 2784, as 2784 separate jobs.
- `%200` - but never more than 200 at the same time. This is politeness towards
  the other users, and it also keeps the shared filesystem from being hammered.
- `--time=06:00:00` - kill any single cell that runs longer than six hours.
  The limits are set from what the cells took on the cluster, not from the
  estimate, which gets the median right and the tail wrong: on the first run
  128 cells were killed at limits of one to three hours. They differ per phase
  and each line carries its own; they come from
  `TIME_LIMITS` in `campaign/cells/cost.py`, and a test refuses any limit less
  than 1.5x the longest cell of its phase.

Each `sbatch` prints a job number. Write it down; you need it in step 5.

Some clusters refuse large arrays. `MaxArraySize` caps the highest task
*index*, not the number of tasks - with the common default of 1001 no line past
1000 can be submitted at all, however the range is cut, and `submit.sh` says so
before `sbatch` does. Split the files instead, into pieces that each start at line
1, in a directory of their own, and submit each piece as a phase. The first
column of every line still names the phase it belongs to, so a piece runs, writes
and is collected exactly as the whole would:

```bash
N=$(( $(scontrol show config | awk '/^MaxArraySize/ {print $3}') - 1 ))
D=campaign/manifest/split && mkdir -p $D && cp campaign/manifest/*.tsv campaign/manifest/skipped.txt $D/
for p in bound constrained comparisons; do split -l $N -d --additional-suffix=.tsv $D/$p.tsv $D/$p-part; done
./campaign/submit.sh bound-part00 --manifest $D --time 02:00:00
```

and so on for every `-partNN` file. `--time` has to be given: the limits are kept
per phase, and `bound-part00` is not one. `collect.py --manifest $D` audits
the directory as it is, pieces and wholes alike.

### Which mask M2 varies in

When IDrop carries M2, the subspace the variation writes in is either the one
the scoring read or a second draw at the same rate. The campaign runs the first,
which is `indD_cx_mode: shared` in `idrop.yaml`, and it already measures the
second against it: in the ablation phase `abl-110c` is the pair sharing one mask
and `abl-110` is `m1,m2`, the same two mechanisms drawn apart, on the same
functions and hosts, and the comparisons pair them.

To run *everything* the other way instead, write a manifest for it and give it
its own results tree - the version names are the same under either reading, so
one campaign written over the other leaves a tree that is half each with nothing
on disk saying which:

```bash
python3 campaign/make_manifest.py --cx-mode independent --out campaign/manifest/independent
DEAPSLEEP_RESULTS=$HOME/deapsleep2-results-independent ./campaign/submit.sh bound --manifest campaign/manifest/independent
```

and the same for every phase; `submit.sh` counts the manifest and prints the
results directory before it submits. Collect and draw into places of their own
too, or the tables and figures land on the main campaign's:

```bash
python3 campaign/collect.py --results ~/deapsleep2-results-independent --manifest campaign/manifest/independent --out campaign/tables-independent
python3 campaign/figures.py --tables campaign/tables-independent --out campaign/figures-independent
```

---

## Step 5 - the comparisons, after the rest has finished

This phase reads the results of the others, so it must run last. Rather than
waiting and watching, tell the cluster to start it by itself:

```bash
JOB_BOUND=$(PHASE=bound sbatch --parsable --array=1-2784%200 --time=06:00:00 campaign/run.sbatch)
JOB_CONS=$(PHASE=constrained sbatch --parsable --array=1-3056%200 --time=12:00:00 campaign/run.sbatch)
JOB_MULTI=$(PHASE=multi sbatch --parsable --array=1-194%70 --time=12:00:00 campaign/run.sbatch)
JOB_ABL=$(PHASE=ablation sbatch --parsable --array=1-480%120 --time=04:00:00 campaign/run.sbatch)
JOB_RATES=$(PHASE=rates sbatch --parsable --array=1-128%64 --time=04:00:00 campaign/run.sbatch)
JOB_EST=$(PHASE=estimator sbatch --parsable --array=1-120%120 --time=06:00:00 campaign/run.sbatch)

PHASE=comparisons sbatch \
    --dependency=afterok:$JOB_BOUND:$JOB_CONS:$JOB_MULTI:$JOB_ABL:$JOB_RATES:$JOB_EST \
    --array=1-5667%200 --time=00:30:00 --mem=4G campaign/run.sbatch
```

`afterok` means "start when those jobs have finished, and only if they
finished without errors". **Every phase the comparisons read has to be in
that list.** Depending on `bound` alone starts them while `constrained` is
still running, and each constrained pair then fails on a file that is not
there yet. `reference` is left out on purpose: it runs D = 50, which no
comparison pairs.

Every line compares one method against **its own** baseline - same algorithm,
same problem, same budget - and produces the tables and figures.

---

## Step 6 - collect the results

Back on the login node; this only reads files.

```bash
python3 campaign/collect.py --results ~/deapsleep2-results
python3 campaign/figures.py --tables campaign/tables --out campaign/figures
```

It writes into `campaign/tables/`:

- **`cec_table.csv`** - for each cell, the best, worst, median, mean and standard
  deviation of the error. The table a CEC paper prints.
- **`friedman.csv`** - a ranking of the methods within each algorithm, over all
  the problems, with the Friedman test and the difference two average ranks must
  exceed before you can say they differ. One ranking per **design**, not one per
  algorithm: the five methods against the baseline, the ablation cube against
  `abl-000`, the rate sweep and the estimator comparison each against their own.
  They cover different cells - 29 functions, 8, 8 and 3 - and a Friedman test is
  a complete block design, so `ga_D10` and `ga_D10_ablation` are two rows.
- **`winners.csv`** - wins, ties and losses against the baseline. Three columns
  decide, not one: the p-value; the same p-value corrected for the fact that the
  campaign runs ninety of these tests, which at 5% would produce four
  "significant" results out of thin air; and an effect size that says how big the
  difference is rather than how sure we are it is not zero. The correction is
  applied within one design and one metric - a table is read one design at a
  time, and the `design` and `against` columns say which.
- **`mo_table.csv`**, **`mo_friedman.csv`**, **`mo_winners.csv`** - the same
  three, for the problems with more than one objective. They are separate files
  because they are not the same table: a single-objective cell reports the error
  against a known optimum, a multi-objective one reports IGD, the hypervolume and
  the share of runs that ended feasible, and the two have no column in common.
  The ranking is on IGD; `mo_winners.csv` also carries the hypervolume, which is
  the one metric here where more is better. The Holm correction is applied within
  each metric, since a table is read one metric at a time; the `metric` column
  says which family a row belongs to.
- **`missing.txt`** - cells that produced nothing, in three groups: never ran,
  ran but left nothing readable, and **ran but were never compared**. The last
  group is the one that hides: the run writes the hall of fame and the comparison
  writes the table, so a cell whose comparison never happened looks finished from
  the outside and appears in no table at all. A fourth group is not a gap: the
  176 IDrop cells on problems of two variables, which the manifest does not
  write because IDrop always keeps two and would drop nothing there. They come
  from `skipped.txt` beside the manifests, each with its size.

**Open `missing.txt` first, every time.** A campaign with holes in it still
produces averages, and they will be wrong in a way nobody notices.

On constrained problems the table also carries what those protocols require: how
often a run found any solution satisfying the constraints, by how much the
constraints are broken at the reported solution, and how many are broken by more
than 1, 0.01 and 0.0001. On constrained problems with more than one objective,
the same question is the feasible share in `mo_table.csv`, and a run that never
found a feasible solution contributes no IGD - its points are not solutions, and
measuring the distance to them reports a number about nothing.

---

## Step 6b - the substitution vectors, which need no results at all

`indD_strg=substitute` fills a dropped variable with 1 when zeroing it empties
the objective and with 0 otherwise. Which it is, is decided once per run by a
scan over the variables, before any generation - so the vector can be had from
the scan alone, without running the campaign:

```bash
python3 campaign/substitution.py
python3 campaign/figures.py --tables campaign/tables --out campaign/figures
```

It writes **`substitution.csv`** - one line per run of every instance the
`bound` and `estimator` phases name, with the vector as digits, the seed, and
the strategy the campaign actually configures there. `--phase` takes another
phase, `--runs` fewer runs for a quick look.

The figures group it the way the question is asked - by function, over all the
runs of that function:

- **`substitution_D*`** - one panel per dimension: how often the scan writes 1,
  per variable, one row per instance.
- **`substitution_runs_D*`** - the raw binary vectors, run by run, and only for
  the instances whose runs disagree. Where they all agree there is nothing in it
  that the panel above does not already show.

As it stands the scan writes 0 on every instance but one, 25 entries of 67080
being 1 - which is worth knowing before reading the estimator phase, because
where the filler is always 0 `sub-ipw` and `sub-raw` differ by the correction
alone and not by what they put in the gap.

The one is `rw_step_cone_pulley`, and it is the case the rule exists for: in
every one of its 25 runs the scan marks exactly the fifth variable, the belt
width, and zeroing it sends the objective to 0 - the weight is a product with it.

The scan asks whether zeroing a variable leaves `|F| < 1e-6`. It used to ask
`F < 1e-6`, which every variable of a negative objective passes: `g1`, at about
-169 where it is scanned, had all 13 marked critical in all 25 runs.

---

## Watching and fixing

```bash
squeue -u $USER                    # what is running
squeue -u $USER -t PD | wc -l      # how many are waiting (PD = pending, normal)
sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,ExitCode
scontrol show job JOBID            # everything about one job
scancel JOBID                      # stop the whole array
scancel JOBID_17                   # stop only task 17
```

Output lands in `logs/`. The name is `deapsleep_JOBID_TASK.out`, so
`logs/deapsleep_12345_17.err` is what task 17 complained about.

If some tasks failed, find them and resubmit only those:

```bash
sacct -j JOBID -n -X -s F --format=JobID%30 | grep -oP '_\K\d+' | paste -sd,
PHASE=bound sbatch --array=THE_NUMBERS_IT_PRINTED campaign/run.sbatch
```

Rerunning a cell reproduces it exactly: the seed is the one written on that
line of the manifest, not the task number, so a line is the same run whatever
position it is submitted in.

---

## Driving it: one file for the cluster, one command per block

Three things are separate on purpose, and each has one place.

**The cluster** is `campaign/site.env`, and it is the only file a move to another
machine touches. Queue, modules, where the checkout and the results live. Leave a
value empty and the flag is simply not passed, which is the right answer on a
cluster with no accounts or no QOS.

```bash
sinfo -s                                              # the partitions
sacctmgr show assoc user=$USER format=account,qos     # what you may use
$EDITOR campaign/site.env                             # then fill in three lines
```

**The block** is chosen when the manifest is written. Every filter composes, and
the seeds are the campaign's own - a subset is the same experiment, run in part,
not a different one:

```bash
# everything, as the paper defines it
python3 campaign/make_manifest.py

# one block: the two RDE hosts, D = 30 only, IDrop and PDrop against their
# baselines, on the two phases that produce a table
python3 campaign/make_manifest.py --hosts rdex rde26 --dims 30 \
        --mechanisms idrop pdrop --phases bound comparisons --out campaign/manifest/rde-block

# one function, every host, for a quick look
python3 campaign/make_manifest.py --funcs 5 --dims 10 --out campaign/manifest/f5
```

| flag | what it selects |
|---|---|
| `--hosts` | `ga de lshade nlshade-rsp lsrtde rdex rde26 cmaes` |
| `--dims` | number of variables, e.g. `10 30 50` |
| `--funcs` | CEC2017 function numbers, 1..30 (F2 is never run) |
| `--mechanisms` | `idrop pdrop pexempt m1 m2`. A cell is kept when **every** layer it uses was asked for, so `--mechanisms idrop pdrop` returns IDrop, PDrop *and* I&PDrop1. The baselines always come too |
| `--phases` | `bound constrained multi ablation rates estimator reference comparisons` |

A rate is not a filter, because a rate is not a cell: `rates` is the phase that
sweeps it, and a one-off rate is an argument to a run -
`--indD_rate=0.75` or `--indD_rate=[0.75,0.05]` for the annealed schedule.

`--cx-mode` is not a filter either: it keeps every cell and writes
`--indD_cx_mode` onto the ones that carry IDrop, so the whole campaign can be
run under either reading of M2's subspace. See **Which mask M2 varies in** above
for why a second campaign needs its own results tree.

**The submission** is `campaign/submit.sh`. It reads `site.env`, counts the
manifest, and prints exactly what it will run before running it:

```bash
./campaign/submit.sh bound --dry-run                  # print the sbatch line, submit nothing
./campaign/submit.sh bound                            # the whole phase
./campaign/submit.sh bound --manifest campaign/manifest/rde-block
./campaign/submit.sh bound --array 1-200              # a slice, to try the water
./campaign/submit.sh reference --time 06:00:00        # override the phase's limit
PARTITION=debug ./campaign/submit.sh bound --dry-run  # one call, without editing anything
```

Anything it does not recognise is passed straight to `sbatch`, so
`--mem=4G`, `--nodelist=...` and the rest work as usual.

## Do the algorithms reproduce the published results?

**Digit for digit, no - and no reimplementation can.** The published numbers come
from C++ programs that draw random numbers in their own order. A seed reproduces
*that program*, not the algorithm. Change the language and the trajectories part
company after the first generation, with every setting identical. Anyone claiming
otherwise is comparing two builds of the same code.

What a reimplementation *can* show, and what `campaign/validate_baselines.py`
checks:

1. **The settings.** Every constant the paper prescribes, printed next to the one
   the code uses. `python3 campaign/validate_baselines.py --params` - instant.
2. **The structure.** How the population shrinks, how the memory updates, what
   each host does when a solution leaves the allowed range - one suite per
   family, in `deapsleep/tests/shade`, `deapsleep/tests/rde` and
   `deapsleep/tests/cmaes`, read straight off the reference sources. They
   differ between algorithms, and they differ here too.
3. **The distribution.** Under the published protocol, the median result must
   fall inside the published best-to-worst interval, and a function the reference
   solves exactly must be solved here too.

```bash
python3 campaign/validate_baselines.py --params
python3 campaign/validate_baselines.py --results ~/deapsleep2-results \
    --reference campaign/references/lshade_cec2017.csv
```

There is also a stronger check in `deapsleep/tests/reference`: two of the
algorithms written a second time from scratch, straight out of the papers,
sharing no code with the package, and compared distribution against distribution.
That is what caught a real difference in how the population is updated.

Note that the L-SHADE table in hand is for **CEC2014** while the campaign runs
**CEC2017**. A direct number-to-number check needs a published CEC2017 table;
adding one means adding a CSV with columns `dim,func,best,worst,median,mean,std`.
Two exist for CEC2017 - L-SRTDE and NL-SHADE-RSP, third-party reproductions with
the raw runs released, at D = 10 and D = 30 - and `campaign/references/` also holds
the tables produced here by running each algorithm's own implementation over the
same functions: L-SHADE and DE at every dimension the campaign uses, CMA-ES at
D = 10 and 30, and L-SRTDE and NL-SHADE-RSP at D = 50, which is the one the
published tables do not reach. Seven of the eight hosts have a reference; the GA
cannot have one, and `make_reference.py --host ga` prints the reason.

**The two RDE hosts are a case of their own.** The competition publishes a
U-score, not a per-function table, so there is nothing to compare a median
against - but both authors release their code, and it compiles. Their reference
is therefore that code, built and run here under the same protocol, which is the
same standing as the minionpy entries. Point the builder at a checkout and it
does the rest:

```bash
git clone https://github.com/SichenTao/IEEE-CEC-2025-Competition-RDEx-Series
git clone https://github.com/SichenTao/RDE26-SOP
export RDE_SOURCE_RDEX=$PWD/IEEE-CEC-2025-Competition-RDEx-Series/RDEx_SOP/code/rdex-sop
export RDE_SOURCE_RDE26=$PWD/RDE26-SOP/code/rde26-sop/src

python3 campaign/make_reference.py --host rdex  --dims 10 30 50 --runs 51 --jobs 8
python3 campaign/make_reference.py --host rde26 --dims 30 --runs 51 --jobs 8
```

`rde26` is D = 30 only, and refuses anything else rather than producing a table
that looks comparable and is not: its entry point passes N = 435 whatever the
dimension it is handed, so at D = 10 the authors' code would be running a
population three times the one this package prescribes.

For the algorithms themselves rather than their tables there is a second check,
which compares the package against those same binaries run by run:

```bash
python3 scripts/rde_reference_check.py --host rdex --source $RDE_SOURCE_RDEX
python3 scripts/rde_reference_check.py --host rde26 --source $RDE_SOURCE_RDE26         --dim 30 --budget 30000 --seeds 25
```

---

## Things that will bite you

**The budget is a ceiling, not a target.** A run stops the moment it has used its
evaluations, part-way through a generation if necessary. Letting the generation
finish would overshoot, by a different amount for each algorithm, and then
"same budget" is not the same budget. A run also stops early if it reaches the
known optimum, which is what the protocol says and which saves a lot of time.

**One evaluation costs one unit, always.** Every path that calls the objective is
charged: the offspring, the extra scan one dropout strategy makes, the probe
another makes when it starts, the derivatives the constraint repair needs. This
is checked by counting the calls at the problem itself and comparing with the
counter, for every algorithm and every method - because a method that gets even
one call for free is a method that looks better than it is.

**The two versions being compared share their random numbers.** Run 3 of the
baseline and run 3 of the method start from the same population and differ only
in the mechanism. That is what makes the paired test paired, and it makes the
comparison sharper: the difference you measure is the mechanism, not where the
two happened to start. The seed belongs to the problem, not to the job number.

**Results go on scratch, not in your home directory.** The campaign writes tens
of thousands of files. `DEAPSLEEP_RESULTS` decides where; the default is
`~/deapsleep2-results`.

```bash
export DEAPSLEEP_RESULTS=/scratch/$USER/deapsleep2-results
```

**One core each.** The scripts set `OMP_NUM_THREADS=1` and friends. Without it,
numpy starts a thread per core inside one of the algorithms, 200 tasks on one
machine fight over the same cores, and everything runs slower.

**Write list values without spaces.** `--indD_rate=[0.5,0.1]`, not
`[0.5, 0.1]`. Anything containing a space is read as a separate word and gets
swallowed by whichever option came before it.

**The bias correction, and where it may be used.** Dropping variables makes an
evaluation cheap and the estimate biased: on average it comes out at (1 - rate)
of the truth. There is a correction that divides that back out, and it is exact
when the objective is a sum over its variables taken one at a time. Almost
nothing in the campaign is: the CEC functions are shifted and rotated, the
constrained ones are not separable, and 23 of the 30 multi-objective ones couple
their variables. So those phases estimate with the population mean and leave it
uncorrected.

The `estimator` phase is where the correction gets used. Three functions that
*are* separable - sphere, rastrigin, schwefel - with the correction on, with it
off, and with the population mean, side by side against a baseline that drops
nothing. It is the one place the question can be asked cleanly: is an unbiased
but noisier estimate worth more than a biased but steadier one, when
unbiasedness is actually on the table?

**Three constrained suites, on purpose.** CEC2017-C is the one that counts: the
competition has used it since 2024 and CEC2026 uses it, so that is what a
submission is read against. The g-suite is the old, synthetic check whose answers
are known exactly. The CEC2020 set is real mechanical designs.

**One problem has no answer.** g20 has no known solution that satisfies its
constraints - the organisers' own report says its best known solution "is
slightly infeasible". It stays in the campaign because leaving it out is a choice
you have to declare; the feasibility column makes it visible.

**The ablation is a cube plus two extra cells.** M1 is the first half of IDrop.
M2 is *not* the second half: it uses an independent mask, and measured over 400
draws it coincides with the evaluation mask 0% of the time against 100% for the
real IDrop. So IDrop is not a corner of the 2×2×2 cube - it is its coupled
counterpart, and `abl-110c` and `abl-111c` are what let you measure what the
shared mask is worth.
