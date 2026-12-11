"""Discrete Bayes update for precomputed TM-P predictions and a frozen history split.

Use independent calibration summaries with specified measurement errors. This tool
does not generate training data, select priors, validate M1, or admit a material.
"""
import argparse
import json

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def numeric(value, shape, name):
    x = np.asarray(value, dtype=np.float64)
    check(x.shape == shape and np.isfinite(x).all(), name)
    return x


def average_rank(x):
    values, index, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-.5*(counts-1))[index]


def update(observed, predicted, sigma, prior):
    """A finite parameter bank with explicit prior probability mass on each row."""
    check(np.all(sigma > 0.) and np.all(prior > 0.) and np.isclose(prior.sum(), 1.), 'sigma / prior')
    with np.errstate(over='raise', invalid='raise'):
        logw = np.log(prior) - .5 * np.sum(((predicted-observed)/sigma)**2, axis=1)
        weights = np.exp(logw-logw.max())
        return weights / weights.sum()


def evaluate(data, held):
    """One paired pre-registered effect and one peak per independent held-out case.

    predicted, effect_draws and peak_draws have layout (candidate, case). Fitting
    uses observed/predicted/sigma exclusively on the training cases. effect and
    peak are the corresponding reference measurements used only for scoring.
    """
    names = ('id', 'history')
    ids, history = [np.asarray(data[k]) for k in names]
    check(ids.ndim == 1 and history.shape == ids.shape and all(
        v.dtype.kind == 'U' and np.all(np.char.str_len(v)>0) for v in (ids,history)), 'labels')
    check(np.unique(ids).size == ids.size, 'duplicate cases')
    test = history == held
    train = ~test
    n = ids.size
    check(test.sum() >= 3 and train.sum() > 0, 'too few train / held-out cases')
    k = len(data['prior'])
    check(k >= 2, 'need more than one candidate')
    prior = numeric(data['prior'], (k,), 'prior')
    obs, sigma, effect, peak = [numeric(data[key], (n,), key)
                                for key in ('observed', 'sigma', 'effect', 'peak_N')]
    pred, efe, pk = [numeric(data[key], (k,n), key)
                     for key in ('predicted', 'effect_draws', 'peak_draws_N')]
    check(np.all(peak[test] > 0.) and np.all(pk[:,test] >= 0.), 'invalid forces')
    post = update(obs[train], pred[:,train], sigma[train], prior)
    e = effect[test]
    e_pred = post @ efe[:,test]
    p_pred = post @ pk[:,test]
    x, y = average_rank(e), average_rank(e_pred)
    valid = np.ptp(x)>0 and np.ptp(y)>0
    rho = float(np.corrcoef(x,y)[0,1]) if valid else None
    wrong = np.sign(e) != np.sign(e_pred)
    peak_err = np.abs(p_pred/peak[test]-1.)
    passed = bool(not wrong.any() and rho is not None and rho>=.8 and peak_err.max()<=.15)
    return dict(ok=True, held=str(held), fit_cases=int(train.sum()), test_cases=int(test.sum()),
                posterior_mass=post.tolist(), effective_candidates=float(1./(post@post)),
                sign_mismatch_ids=ids[test][wrong].tolist(), spearman=rho,
                worst_relative_peak_error=float(peak_err.max()),
                worst_case=str(ids[test][np.argmax(peak_err)]),
                metric_passed=passed, scope='metrics only, no automatic admission or evidence of M1')


def selftest():
    # A dimensionless data-flow test; never substitute for held-out MPM.
    n = 7
    r = np.array([-3.,0.,2.,-1.,1.,1.,3.])
    data = dict(id=np.arange(n).astype(str), history=np.array(['A','A','B','C','C','C','C']),
                prior=[.5,.5], sigma=np.ones(n), observed=r.copy(), predicted=np.array([r, r+5.]),
                effect=r.copy(), effect_draws=np.array([r, r]), peak_N=np.ones(n),
                peak_draws_N=np.ones((2,n)))
    first = evaluate(data, 'C')
    check(first['metric_passed'], 'positive control')
    data['observed'][3:] = -1000.
    check(first == evaluate(data,'C'), 'holdout leak')
    data['effect'][3] *= -1.
    check(not evaluate(data,'C')['metric_passed'], 'wrong sign passed')
    data['effect'][3] *= -1.
    data['peak_N'][5] = 1.5
    check(not evaluate(data,'C')['metric_passed'], 'large peak error passed')
    data['effect_draws'][:] = 1.
    check(evaluate(data,'C')['spearman'] is None, 'constant ranks')
    return dict(ok=True, scope='synthetic regression checks only', m2=False, checks=5)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz')
    parser.add_argument('--held')
    args = parser.parse_args()
    if args.npz is None and args.held is None:
        result = selftest()
    elif args.npz and args.held:
        with np.load(args.npz, allow_pickle=False) as bank:
            result = evaluate(bank, args.held)
    else:
        parser.error('supply both --npz and --held, or neither for self-test')
    print(json.dumps(result, allow_nan=False))
