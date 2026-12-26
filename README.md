# Early VO2max

A VO2max test ends when the athlete cannot run any further. That rules it out for many patients, and
costs a healthy athlete a day of training. This project asks how much of the answer is already there
if you stop early.

Data: 992 treadmill tests from the University of Malaga, recorded breath by breath
([PhysioNet](https://doi.org/10.13026/7ezk-j442)). After removing tests with missing gas or heart-rate
data and tests that were not maximal, 863 tests from 756 athletes remain.

![Prediction error by cutoff](results/figures/error_by_cutoff.png)

## Results

Test stopped at 85% of age-predicted maximum heart rate, about two thirds of the way through
(830 tests, athletes never shared between training and test folds):

| Method | Mean error in VO2max (mL/kg/min) | R² |
|---|---|---|
| Age, sex, body size | 5.48 | 0.33 |
| Textbook: extend the VO2–heart rate line to predicted max | 4.74 | 0.44 |
| Same, recalibrated on training athletes | 4.48 | 0.52 |
| Kinetic model alone, recalibrated | 4.18 | 0.58 |
| **Full model** | **3.21** (95% CI 3.03–3.40) | **0.76** |

The full model's error is 28% lower than the recalibrated textbook method (difference 1.26, CI 1.06–1.48).
Its 90% intervals contained the true value 89.9% of the time.

Stopping earlier still works, but less well: at 70% of predicted maximum heart rate (46% of the way
through) the error is 4.19.

## The labels drift

Some athletes were tested more than once. In 83 pairs of tests less than a year apart, measured VO2max
moved a lot while performance did not. One runner went from 59.6 to 45.2 mL/kg/min while reaching a
slightly higher top speed.

![Repeat tests](results/figures/repeat_tests.png)

If fitness had changed, peak speed should have changed too. It barely did (rank correlation 0.20). What
VO2max did follow was the oxygen reading at an easy 10 km/h (0.70). The simplest explanation is that the gas
analyser's calibration shifted between sessions. The data cannot prove that, because running economy could
also change, but it matters for how the results are read:

- The full model sees gas readings from the same session as the label, so it partly learns that session's
  offset. It predicts what *this lab's equipment* would have read at exhaustion.
- A model given only heart rate and speed cannot see the offset. For VO2max it looks weak (5.11, against
  5.48 from age, sex and body size).
- For peak speed, which does not depend on the analyser, heart rate and speed cut the error from 1.57 to
  1.16 km/h (26%).

## How it works

![One athlete](results/figures/example.png)

**Kinetics.** VO2 lags behind the work being done, so the reading during a ramp is always out of date.
I model VO2 and heart rate as first-order systems, `tau * dy/dt = demand(speed) - y`, with a step in
demand where walking becomes running. For a fixed `tau` the solution is linear in the other parameters,
so each fit is a one-dimensional search around a least-squares solve.

**Population prior.** Two minutes of jogging do not pin down four parameters; early fits gave time constants
stuck at their limits and absurd slopes. The fix is a Gaussian prior learned from complete tests of the
*training* athletes, with the noise variance inflated because consecutive breaths are correlated.

**Prediction.** The fitted parameters, gas-exchange ratios at the cutoff and body size feed a blend of ridge
regression and gradient boosting. The blend weight and interval width come from inner cross-validation.

**Leakage.** The cutoff uses *age-predicted* maximum heart rate. Cutting at a share of the athlete's true
maximum would reveal the answer through the length of the window. One of the tests overwrites everything
after the cutoff and checks that no feature changes.

## Limits

- One lab, mostly young men (15% of all tests were women). It has not been tried on patients or other equipment.
- Tests whose gas-exchange ratio peaked below 1.05 were removed using data from the end of the test, so these
  results apply to people who would have given a maximal effort.
- An error of 3.2 mL/kg/min is fine for grouping athletes and too coarse for tracking one athlete's season.

## Run it

```bash
conda create -n earlyvo2 python=3.12 && conda activate earlyvo2
pip install -r requirements.txt
python run.py        # downloads the data, cross-validates, writes results/metrics.json
python figures.py
python -m pytest
```

The data is licensed CC BY-NC-SA 4.0 and is not included here.

Mongin D, García Romero J, Alvero Cruz JR. *Treadmill Maximal Exercise Tests from the Exercise Physiology
and Human Performance Lab of the University of Malaga* (v1.0.1). PhysioNet, 2021. doi:10.13026/7ezk-j442
