"""Exact posterior of tree frailty with the Bernoulli likelihood, Pr(y_is = 1) = 1 - exp(-lam_is * theta_i),
compared with the Poisson approximation of the paper, which gives the posterior Gamma(a + O_i, a + sum_s lam_is).
The hyperparameters, the prior Gamma(a, a) and lam_is = E_is * rho_c are kept fixed (as in the paper, the posterior of theta uses E * rho).
Trees without any report have the same posterior under both likelihoods, so only those with O_i >= 1 are integrated.
The integral is computed on a grid of u = log(theta)."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import gamma as G

U = np.linspace(np.log(1e-4), np.log(2e3), 3000)
TH = np.exp(U)


def posterior(Y, LAM, a, exact=True, block=1000):
    """Posterior mean of theta and Pr(theta > 3) for each row. Y and LAM are N x S. With exact=False it uses Poisson on the grid (check)."""
    N = Y.shape[0]
    mean = np.empty(N); p3 = np.empty(N)
    for i0 in range(0, N, block):
        y = Y[i0:i0 + block, :, None]; lam = LAM[i0:i0 + block, :, None]; x = lam * TH[None, None, :]
        if exact:
            ll = np.where(y > 0, np.log(-np.expm1(-np.maximum(x, 1e-300))), -x).sum(1)
        else:
            ll = (y * np.log(np.maximum(x, 1e-300)) - x).sum(1)
        lp = a * U[None, :] - a * TH[None, :] + ll          # density with respect to du: theta^(a-1) e^(-a theta) * theta
        lp -= logsumexp(lp, axis=1, keepdims=True)
        w = np.exp(lp)
        mean[i0:i0 + block] = (w * TH).sum(1)
        p3[i0:i0 + block] = w[:, TH > 3].sum(1)
    return mean, p3


def compare(Y, LAM, a):
    """Returns the mean and Pr(theta > 3) with Poisson (closed form) and exact, for all trees."""
    O = Y.sum(1); r = a + LAM.sum(1)
    m_p = (a + O) / r; p_p = G.sf(3, a + O, scale=1 / r)
    m_e, p_e = m_p.copy(), p_p.copy()
    idx = np.where(O > 0)[0]
    m_e[idx], p_e[idx] = posterior(Y[idx], LAM[idx], a, exact=True)
    # numerical check: the grid with Poisson must reproduce the closed form
    chk = idx[:2000]
    m_c, p_c = posterior(Y[chk], LAM[chk], a, exact=False)
    err = dict(mean=float(np.abs(m_c - m_p[chk]).max()), p3=float(np.abs(p_c - p_p[chk]).max()))
    return m_p, p_p, m_e, p_e, err


def jaccard(a, b): return float((a & b).sum() / max((a | b).sum(), 1))
