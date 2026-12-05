"""
Laços do filtro GAS e do seu gradiente analítico (modo reverso), escritos só com
arrays e números para serem compilados pelo numba. Sem numba, o mesmo código roda
em Python puro (mais lento, mesmos resultados).

Ordem do vetor de derivadas `d`: mu1, mubar, beta, alpha, rho, alpha_psi, log_sigma, phi, kappa.
"""

import math

import numpy as np

try:
    from numba import njit

    NUMBA = True
except ImportError:  # pragma: no cover
    NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

ORDEM_D = ("mu1", "mubar", "beta", "alpha", "rho", "alpha_psi", "log_sigma", "phi", "kappa")


@njit(cache=True)
def filtro_nucleo(l, xb, mu1, mubar, beta, alpha, rho, a_psi, fbar, nu, phi, kappa, tdist, din, const, guardar):
    """Filtro GAS. Devolve (ll, ok, m, sigma, mu, psi, mu_T+1, psi_T+1, f_T+1).
    Com guardar=False os arrays têm tamanho 1 (não usados)."""
    T = l.shape[0]
    n = T if guardar else 1
    M = np.empty(n)
    S = np.empty(n)
    MU = np.empty(n)
    PSI = np.empty(n)
    mu = mu1
    psi = 0.0
    f = fbar
    c_mu = (1.0 - beta) * mubar
    c_f = (1.0 - phi) * fbar
    if tdist:
        a_mu = 1.0 + 3.0 / nu
        a_f = (nu + 3.0) / (2.0 * nu)
        h = (nu + 1.0) / 2.0
    else:
        a_mu = 1.0
        a_f = 0.5
        h = 0.0
    ll = 0.0
    sf = 0.0
    for t in range(T):
        sig = math.exp(f)
        m = mu + psi + xb[t]
        e = l[t] - m
        w = e * e / (sig * sig)
        if tdist:
            ll += const - f - h * math.log1p(w / nu)
            s = a_mu * e / (1.0 + w / nu)
            if din:
                sf = a_f * ((nu + 1.0) * w / (nu + w) - 1.0)
        else:
            ll += const - f - 0.5 * w
            s = e
            if din:
                sf = 0.5 * (w - 1.0)
        if guardar:
            M[t] = m
            S[t] = sig
            MU[t] = mu
            PSI[t] = psi
        mu = c_mu + beta * mu + alpha * s
        psi = rho * psi + a_psi * s
        if din:
            f = c_f + phi * f + kappa * sf
            if f > 5.0 or f < -15.0:
                return -1e12, False, M, S, MU, PSI, mu, psi, f
        if not (-1e6 < mu < 1e6):
            return -1e12, False, M, S, MU, PSI, mu, psi, f
    return ll, True, M, S, MU, PSI, mu, psi, f


@njit(cache=True)
def gradiente_nucleo(l, xb, mu1, mubar, beta, alpha, rho, a_psi, fbar, nu, phi, kappa, tdist, din, const):
    """Log-verossimilhança e derivadas exatas (passo direto + passo reverso).
    Devolve (ll, ok, d, g_xb), com g_xb[t] = d ll / d xb_t."""
    T = l.shape[0]
    MU = np.empty(T)
    PSI = np.empty(T)
    F = np.empty(T)
    E = np.empty(T)
    W = np.empty(T)
    S = np.empty(T)
    SF = np.empty(T)
    d = np.zeros(9)
    g_xb = np.zeros(T)
    c_mu = (1.0 - beta) * mubar
    c_f = (1.0 - phi) * fbar
    if tdist:
        a = 1.0 + 3.0 / nu
        af = (nu + 3.0) / (2.0 * nu)
        h = (nu + 1.0) / 2.0
    else:
        a = 1.0
        af = 0.5
        h = 0.0
    mu = mu1
    psi = 0.0
    f = fbar
    ll = 0.0
    for t in range(T):
        sig2 = math.exp(2.0 * f)
        e = l[t] - mu - psi - xb[t]
        w = e * e / sig2
        if tdist:
            ll += const - f - h * math.log1p(w / nu)
            s = a * e * nu / (nu + w)
            sf = af * ((nu + 1.0) * w / (nu + w) - 1.0) if din else 0.0
        else:
            ll += const - f - 0.5 * w
            s = e
            sf = 0.5 * (w - 1.0) if din else 0.0
        MU[t] = mu
        PSI[t] = psi
        F[t] = f
        E[t] = e
        W[t] = w
        S[t] = s
        SF[t] = sf
        mu = c_mu + beta * mu + alpha * s
        psi = rho * psi + a_psi * s
        if din:
            f = c_f + phi * f + kappa * sf
            if f > 5.0 or f < -15.0:
                return 1e12, False, d, g_xb
        if not (-1e6 < mu < 1e6):
            return 1e12, False, d, g_xb
    # passo reverso (adjuntos do estado no período seguinte)
    lm = 0.0
    lp = 0.0
    lf = 0.0
    for t in range(T - 1, -1, -1):
        e = E[t]
        w = W[t]
        s = S[t]
        sf = SF[t]
        ft = F[t]
        sig2 = math.exp(2.0 * ft)
        d[3] += lm * s                   # alpha
        d[5] += lp * s                   # alpha_psi
        d[4] += lp * PSI[t]              # rho
        d[2] += lm * (MU[t] - mubar)     # beta
        d[1] += lm * (1.0 - beta)        # mubar
        Ls = lm * alpha + lp * a_psi
        Lsf = lf * kappa if din else 0.0
        dw_de = 2.0 * e / sig2
        dw_df = -2.0 * w
        if tdist:
            dll_dw = -h / (nu + w)
            ds_dw = -a * e * nu / (nu + w) ** 2
            ds_de = a * nu / (nu + w)
            dsf_dw = af * (nu + 1.0) * nu / (nu + w) ** 2
            dL_de = dll_dw * dw_de + Ls * (ds_de + ds_dw * dw_de) + Lsf * dsf_dw * dw_de
            dL_df = -1.0 + dll_dw * dw_df + Ls * ds_dw * dw_df + Lsf * dsf_dw * dw_df
        else:
            dL_de = -e / sig2 + Ls + Lsf * 0.5 * dw_de
            dL_df = -1.0 + w + Lsf * 0.5 * dw_df
        g_xb[t] = -dL_de
        if din:
            d[8] += lf * sf              # kappa
            d[7] += lf * (ft - fbar)     # phi
            d[6] += lf * (1.0 - phi)     # log_sigma
            lf = lf * phi + dL_df
        else:
            d[6] += dL_df
        lm = lm * beta - dL_de
        lp = lp * rho - dL_de
    d[0] = lm                            # mu1
    if din:
        d[6] += lf
    return ll, True, d, g_xb
