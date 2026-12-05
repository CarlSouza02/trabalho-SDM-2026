"""
Modelo GAS (score-driven) sazonal para log(carga) do SIN.

Observação (l_t = log y_t):
    l_t = mu_t + x_t' gamma + e_t,     e_t = sigma_t * eps_t,
    eps_t ~ N(0, 1)  ou  t de Student com nu graus de liberdade (escala, não desvio-padrão).
    x_t: dia da semana, feriados, Fourier anual (K harmônicos), degraus de definição, dummies de outlier.

Componentes dinâmicos (escore com escala pela inversa da informação de Fisher):
    nível "dois" (padrão): nível de longo prazo integrado + componente transitório AR(1)
        l_t = mu_t + psi_t + x_t' gamma + e_t
        mu_{t+1}  = mu_t + alpha * s_t
        psi_{t+1} = rho * psi_t + alpha_psi * s_t,        psi_1 = 0
    nível "estacionario": mu_{t+1} = (1 - beta) * mubar + beta * mu_t + alpha * s_t   (= ARMA(1,1))
    nível "integrado":    mu_{t+1} = mu_t + alpha * s_t                                (passeio aleatório)
    Normal:  s_t = e_t
    t:       s_t = (1 + 3/nu) * e_t / (1 + e_t^2 / (nu sigma_t^2))       (limitado: robusto a outliers)

Escala dinâmica opcional (f_t = log sigma_t):
    f_{t+1} = (1 - phi) * fbar + phi * f_t + kappa * s^f_t
    Normal:  s^f_t = (e_t^2/sigma_t^2 - 1) / 2
    t:       s^f_t = (nu + 3)/(2 nu) * [ (nu + 1) w_t / (nu + w_t) - 1 ],   w_t = e_t^2 / sigma_t^2

Inicialização explícita: mu_1 e f_1 = fbar são parâmetros estimados.
Previsões k passos à frente por simulação (SMC), como no exercício do AR(1).
"""

from dataclasses import dataclass, field, replace
import math
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, signal, special, stats

from comum import calendario, degraus, fourier_anual


# --------------------------------------------------------------------------- especificação

@dataclass(frozen=True)
class Spec:
    dist: str = "normal"            # "normal" ou "t"
    escala: str = "estatica"        # "estatica" ou "dinamica"
    nivel: str = "dois"             # "dois", "estacionario" ou "integrado"
    K: int = 4                      # harmônicos anuais

    @property
    def nome(self) -> str:
        d = {"normal": "N", "t": "t"}[self.dist]
        e = "" if self.escala == "estatica" else "-sigma"
        n = {"dois": "", "estacionario": "-AR", "integrado": "-RW"}[self.nivel]
        return f"GAS-{d}{e}{n}"


def regressores(datas: pd.DatetimeIndex, K: int, fim_treino: pd.Timestamp, outliers=()) -> pd.DataFrame:
    X = pd.concat([calendario(datas), fourier_anual(datas, K), degraus(datas, fim_treino)], axis=1)
    for d in outliers:
        X[f"out_{pd.Timestamp(d):%Y%m%d}"] = (datas == pd.Timestamp(d)).astype(float)
    return X


def nomes_parametros(spec: Spec, colunas) -> list[str]:
    n = ["mu1"]
    if spec.nivel == "estacionario":
        n += ["mubar", "beta"]
    n += ["alpha"]
    if spec.nivel == "dois":
        n += ["rho", "alpha_psi"]
    n += ["log_sigma"]
    if spec.dist == "t":
        n += ["nu"]
    if spec.escala == "dinamica":
        n += ["phi", "kappa"]
    return n + list(colunas)


# Transformações: vetor livre (otimização) <-> valores naturais
def _logistic(x):
    return 1.0 / (1.0 + math.exp(-x))


def natural(spec: Spec, theta: np.ndarray) -> dict:
    i = 0
    p = {}
    p["mu1"] = theta[i]; i += 1
    if spec.nivel == "estacionario":
        p["mubar"] = theta[i]; i += 1
        p["beta"] = _logistic(theta[i]); i += 1
    else:
        p["mubar"], p["beta"] = 0.0, 1.0
    p["alpha"] = math.exp(theta[i]); i += 1
    if spec.nivel == "dois":
        p["rho"] = math.tanh(theta[i]); p["alpha_psi"] = math.exp(theta[i + 1]); i += 2
    else:
        p["rho"], p["alpha_psi"] = 0.0, 0.0
    p["log_sigma"] = theta[i]; i += 1
    p["nu"] = 2.0 + math.exp(theta[i]) if spec.dist == "t" else math.inf
    i += spec.dist == "t"
    if spec.escala == "dinamica":
        p["phi"] = _logistic(theta[i]); p["kappa"] = math.exp(theta[i + 1]); i += 2
    else:
        p["phi"], p["kappa"] = 0.0, 0.0
    p["gamma"] = np.asarray(theta[i:], dtype=float)
    return p


def livre(spec: Spec, p: dict) -> np.ndarray:
    v = [p["mu1"]]
    if spec.nivel == "estacionario":
        b = min(max(p["beta"], 1e-6), 1 - 1e-9)
        v += [p["mubar"], math.log(b / (1 - b))]
    v += [math.log(max(p["alpha"], 1e-8))]
    if spec.nivel == "dois":
        v += [math.atanh(min(max(p["rho"], -0.9999), 0.9999)), math.log(max(p["alpha_psi"], 1e-8))]
    v += [p["log_sigma"]]
    if spec.dist == "t":
        v += [math.log(max(p["nu"] - 2.0, 1e-3))]
    if spec.escala == "dinamica":
        f = min(max(p["phi"], 1e-6), 1 - 1e-6)
        v += [math.log(f / (1 - f)), math.log(max(p["kappa"], 1e-8))]
    return np.r_[v, p["gamma"]]


# --------------------------------------------------------------------------- filtro

def filtro(spec: Spec, p: dict, l: np.ndarray, xb: np.ndarray, guardar: bool = False):
    """Roda o filtro GAS. Devolve log-verossimilhança (de l) e, se pedido, as séries filtradas.
    O estado retornado é o preditivo para o período seguinte ao último observado."""
    T = len(l)
    mu, f, psi = p["mu1"], p["log_sigma"], 0.0
    beta, alpha, mubar = p["beta"], p["alpha"], p["mubar"]
    rho, a_psi = p["rho"], p["alpha_psi"]
    c_mu = (1.0 - beta) * mubar
    phi, kappa = p["phi"], p["kappa"]
    c_f = (1.0 - phi) * p["log_sigma"]
    din = spec.escala == "dinamica"
    t_dist = spec.dist == "t"
    nu = p["nu"]
    if t_dist:
        const = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
        a_mu = 1.0 + 3.0 / nu
        a_f = (nu + 3.0) / (2.0 * nu)
        h = (nu + 1.0) / 2.0
    else:
        const = -0.5 * math.log(2 * math.pi)
    ll = 0.0
    if guardar:
        M = np.empty(T); S = np.empty(T); MU = np.empty(T); PSI = np.empty(T)
    log1p, exp = math.log1p, math.exp
    for t in range(T):
        sig = exp(f)
        m = mu + psi + xb[t]
        e = l[t] - m
        w = e * e / (sig * sig)
        if t_dist:
            ll += const - f - h * log1p(w / nu)
            s = a_mu * e / (1.0 + w / nu)
            if din:
                sf = a_f * ((nu + 1.0) * w / (nu + w) - 1.0)
        else:
            ll += const - f - 0.5 * w
            s = e
            if din:
                sf = 0.5 * (w - 1.0)
        if guardar:
            M[t] = m; S[t] = sig; MU[t] = mu; PSI[t] = psi
        mu = c_mu + beta * mu + alpha * s
        psi = rho * psi + a_psi * s
        if din:
            f = c_f + phi * f + kappa * sf
            if f > 5.0 or f < -15.0:
                return -1e12, None
        if not (-1e6 < mu < 1e6):
            return -1e12, None
    if not guardar:
        return ll, None
    return ll, {"m": M, "sigma": S, "mu": MU, "psi": PSI, "estado": (mu, psi, f)}


def cdf_padrao(spec: Spec, p: dict, z):
    return stats.t.cdf(z, p["nu"]) if spec.dist == "t" else stats.norm.cdf(z)


# --------------------------------------------------------------------------- estimação

def normal_concentrada(l: np.ndarray, X: np.ndarray, nivel: str):
    """MLE exato do GAS-N com escala estática. Com escore normal (s_t = e_t) o filtro é linear:
    dados os parâmetros dinâmicos, e_t é linear em (mu1, mubar, gamma), que saem por MQO.
    Só os parâmetros dinâmicos são otimizados numericamente.

    nível "dois": u_t - mu1 = e_t * N(L)/D(L), D = (1-L)(1-rho L),
                  N = D + alpha L (1 - rho L) + alpha_psi L (1 - L)  =>  e = (D/N)(u - mu1).
    """
    T = len(l)
    um = np.ones(T)

    def montar(v):
        if nivel == "dois":
            alpha, rho, a_psi = math.exp(v[0]), math.tanh(v[1]), math.exp(v[2])
            D = np.array([1.0, -(1.0 + rho), rho])
            N = D + alpha * np.array([0.0, 1.0, -rho]) + a_psi * np.array([0.0, 1.0, -1.0])
            if np.max(np.abs(np.roots(N))) >= 0.9999:
                return None
            f = lambda x: signal.lfilter(D, N, x, axis=0)
            Z = np.column_stack([f(um), f(X)])
            return f(l), Z, {"alpha": alpha, "rho": rho, "alpha_psi": a_psi, "beta": 1.0}
        if nivel == "estacionario":
            beta, alpha = _logistic(v[0]), math.exp(v[1])
        else:
            beta, alpha = 1.0, math.exp(v[0])
        phi = beta - alpha
        if abs(phi) >= 0.9999:
            return None
        lf = lambda x: x - alpha * signal.lfilter([0.0, 1.0], [1.0, -phi], x, axis=0)
        Z = [phi ** np.arange(T)]  # coef. de mu1
        if nivel == "estacionario":
            Z.append((1 - beta) * signal.lfilter([0.0, 1.0], [1.0, -phi], um))  # coef. de mubar
        return lf(l), np.column_stack(Z + [lf(X)]), {"alpha": alpha, "beta": beta, "rho": 0.0, "alpha_psi": 0.0}

    def obj(v):
        r = montar(v)
        if r is None:
            return 1e12
        ly, Z, _ = r
        b, *_ = np.linalg.lstsq(Z, ly, rcond=None)
        e = ly - Z @ b
        return 0.5 * T * math.log(np.mean(e * e))

    if nivel == "dois":
        grades = [[math.log(a), math.atanh(r), math.log(ap)] for a in (0.02, 0.1) for r in (0.5, 0.9) for ap in (0.3, 0.8)]
    elif nivel == "estacionario":
        grades = [[math.log(b / (1 - b)), math.log(a)] for b in (0.95, 0.99, 0.999) for a in (0.05, 0.2, 0.5)]
    else:
        grades = [[math.log(a)] for a in (0.05, 0.2, 0.5)]
    melhor = None
    for v0 in grades:
        r = optimize.minimize(obj, v0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-8, maxiter=4000))
        if melhor is None or r.fun < melhor.fun:
            melhor = r
    ly, Z, dyn = montar(melhor.x)
    b, *_ = np.linalg.lstsq(Z, ly, rcond=None)
    e = ly - Z @ b
    p = {"mu1": b[0], **dyn, "log_sigma": 0.5 * math.log(np.mean(e * e)), "nu": math.inf, "phi": 0.0, "kappa": 0.0}
    if nivel == "estacionario":
        p["mubar"], p["gamma"] = b[1], b[2:]
    else:
        p["mubar"], p["gamma"] = 0.0, b[1:]
    return p


@dataclass
class Ajuste:
    spec: Spec
    colunas: list
    theta: np.ndarray
    p: dict
    loglik: float          # log-verossimilhança de log(y)
    loglik_y: float        # log-verossimilhança de y (com o jacobiano), comparável entre escalas
    n: int
    convergiu: bool
    mensagem: str
    inicios: pd.DataFrame
    datas: pd.DatetimeIndex
    l: np.ndarray
    X: pd.DataFrame
    filtrado: dict
    fim_treino: pd.Timestamp
    outliers: tuple = ()
    ep: dict = field(default_factory=dict)

    @property
    def k(self):
        return len(self.theta)

    @property
    def aic(self):
        return -2 * self.loglik_y + 2 * self.k

    @property
    def bic(self):
        return -2 * self.loglik_y + math.log(self.n) * self.k

    def pit(self):
        z = (self.l - self.filtrado["m"]) / self.filtrado["sigma"]
        return cdf_padrao(self.spec, self.p, z)

    def residuos_quantilicos(self):
        u = np.clip(self.pit(), 1e-12, 1 - 1e-12)
        return stats.norm.ppf(u)


def _neg_ll(theta, spec, l, X):
    p = natural(spec, theta)
    ll, _ = filtro(spec, p, l, X @ p["gamma"])
    return -ll if np.isfinite(ll) else 1e12


def _neg_ll_grad(theta, spec, l, X):
    """-loglik e seu gradiente analítico (modo reverso / adjunto sobre o filtro).
    A derivada em nu é numérica (diferença central), as demais são exatas."""
    p = natural(spec, theta)
    xb = X @ p["gamma"]
    T = len(l)
    beta, alpha, mubar = p["beta"], p["alpha"], p["mubar"]
    rho, a_psi = p["rho"], p["alpha_psi"]
    phi, kappa, fbar = p["phi"], p["kappa"], p["log_sigma"]
    din = spec.escala == "dinamica"
    tdist = spec.dist == "t"
    nu = p["nu"]
    c_mu = (1.0 - beta) * mubar
    c_f = (1.0 - phi) * fbar
    exp, log1p = math.exp, math.log1p
    if tdist:
        const = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
        a = 1.0 + 3.0 / nu
        af = (nu + 3.0) / (2.0 * nu)
        h = (nu + 1.0) / 2.0
    else:
        const = -0.5 * math.log(2 * math.pi)
    mu, psi, f = p["mu1"], 0.0, fbar
    MU = [0.0] * T; PSI = [0.0] * T; F = [0.0] * T; E = [0.0] * T; W = [0.0] * T; S = [0.0] * T; SF = [0.0] * T
    ll = 0.0
    for t in range(T):
        sig2 = exp(2.0 * f)
        e = l[t] - mu - psi - xb[t]
        w = e * e / sig2
        if tdist:
            ll += const - f - h * log1p(w / nu)
            s = a * e * nu / (nu + w)
            sf = af * ((nu + 1.0) * w / (nu + w) - 1.0) if din else 0.0
        else:
            ll += const - f - 0.5 * w
            s = e
            sf = 0.5 * (w - 1.0) if din else 0.0
        MU[t] = mu; PSI[t] = psi; F[t] = f; E[t] = e; W[t] = w; S[t] = s; SF[t] = sf
        mu = c_mu + beta * mu + alpha * s
        psi = rho * psi + a_psi * s
        if din:
            f = c_f + phi * f + kappa * sf
            if f > 5.0 or f < -15.0:
                return 1e12, np.zeros_like(theta)
        if not (-1e6 < mu < 1e6):
            return 1e12, np.zeros_like(theta)
    # passo reverso
    g_xb = np.empty(T)
    lm = lp = lf = 0.0
    d = dict(mu1=0.0, mubar=0.0, beta=0.0, alpha=0.0, rho=0.0, alpha_psi=0.0, log_sigma=0.0, phi=0.0, kappa=0.0)
    for t in range(T - 1, -1, -1):
        e, w, s, sf, ft = E[t], W[t], S[t], SF[t], F[t]
        sig2 = exp(2.0 * ft)
        d["alpha"] += lm * s
        d["alpha_psi"] += lp * s
        d["rho"] += lp * PSI[t]
        d["beta"] += lm * (MU[t] - mubar)
        d["mubar"] += lm * (1.0 - beta)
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
            d["kappa"] += lf * sf
            d["phi"] += lf * (ft - fbar)
            d["log_sigma"] += lf * (1.0 - phi)
            lf = lf * phi + dL_df
        else:
            d["log_sigma"] += dL_df
        lm = lm * beta - dL_de
        lp = lp * rho - dL_de
    d["mu1"] = lm
    if din:
        d["log_sigma"] += lf
    # gradiente no espaço livre
    nomes = nomes_parametros(spec, [])
    g = []
    for nome, th in zip(nomes, theta):
        if nome == "beta":
            g.append(d["beta"] * beta * (1 - beta))
        elif nome == "phi":
            g.append(d["phi"] * phi * (1 - phi))
        elif nome in ("alpha", "alpha_psi", "kappa"):
            g.append(d[nome] * p[nome])
        elif nome == "rho":
            g.append(d["rho"] * (1 - rho * rho))
        elif nome == "nu":
            hstep = 1e-5
            tp, tm = theta.copy(), theta.copy()
            i_nu = nomes.index("nu")
            tp[i_nu] += hstep; tm[i_nu] -= hstep
            g.append((-_neg_ll(tp, spec, l, X) + _neg_ll(tm, spec, l, X)) / (2 * hstep))
        else:
            g.append(d[nome])
    g = np.r_[g, X.T @ g_xb]
    return -ll, -g


def ajustar(y: pd.Series, spec: Spec, outliers=(), inicial: dict | None = None, n_inicios: int = 4,
            seed: int = 2026, maxiter: int = 3000, erros_padrao: bool = False) -> Ajuste:
    """Máxima verossimilhança com L-BFGS-B (gradiente numérico) e múltiplos inícios."""
    datas = y.index
    fim = datas[-1]
    l = np.log(y.to_numpy(dtype=float))
    Xdf = regressores(datas, spec.K, fim, outliers)
    X = Xdf.to_numpy()

    base = normal_concentrada(l, X, spec.nivel)
    if inicial is not None:
        # reaproveita um ajuste anterior; dummies novas começam em zero
        g = np.zeros(X.shape[1])
        g[: len(inicial["gamma"])] = inicial["gamma"]
        base = {**base, **{k: v for k, v in inicial.items() if k != "gamma"}, "gamma": g}
    rng = np.random.default_rng(seed)
    candidatos = []
    for i in range(n_inicios):
        p0 = dict(base)
        p0["nu"] = [8.0, 4.0, 15.0, 6.0][i % 4] if spec.dist == "t" else math.inf
        if spec.dist == "t" and not math.isfinite(base.get("nu", math.inf)):
            p0["log_sigma"] = base["log_sigma"] - 0.3
        if spec.dist == "t" and math.isfinite(base.get("nu", math.inf)) and i == 0:
            p0["nu"] = base["nu"]
        if spec.escala == "dinamica" and not (i == 0 and base.get("kappa", 0) > 0):
            p0["phi"] = [0.7, 0.9, 0.5, 0.95][i % 4]
            p0["kappa"] = [0.15, 0.05, 0.25, 0.02][i % 4]
        if i > 0:
            p0["alpha"] = base["alpha"] * math.exp(rng.normal(0, 0.3))
            if spec.nivel == "estacionario":
                p0["beta"] = min(0.9999, max(0.5, base["beta"] + rng.normal(0, 0.01)))
            if spec.nivel == "dois":
                p0["alpha_psi"] = base["alpha_psi"] * math.exp(rng.normal(0, 0.3))
                p0["rho"] = min(0.995, max(-0.5, base["rho"] + rng.normal(0, 0.05)))
        candidatos.append(livre(spec, p0))

    linhas = []
    melhor = None
    for i, th0 in enumerate(candidatos):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize.minimize(_neg_ll_grad, th0, args=(spec, l, X), method="L-BFGS-B", jac=True,
                                  options=dict(maxiter=maxiter, maxfun=maxiter * 3, ftol=1e-12, gtol=1e-5))
        linhas.append({"inicio": i, "loglik": -r.fun, "convergiu": bool(r.success), "iteracoes": r.nit, "mensagem": str(r.message)})
        if melhor is None or r.fun < melhor.fun:
            melhor = r
    inicios = pd.DataFrame(linhas)
    p = natural(spec, melhor.x)
    ll, filt = filtro(spec, p, l, X @ p["gamma"], guardar=True)
    aj = Ajuste(spec=spec, colunas=list(Xdf.columns), theta=melhor.x, p=p, loglik=ll, loglik_y=ll - l.sum(), n=len(l),
                convergiu=bool(melhor.success), mensagem=str(melhor.message), inicios=inicios, datas=datas, l=l, X=Xdf,
                filtrado=filt, fim_treino=fim, outliers=tuple(pd.Timestamp(d) for d in outliers))
    if erros_padrao:
        aj.ep = erros_padrao_delta(aj)
    return aj


def hessiana(aj: "Ajuste") -> np.ndarray:
    """Hessiana de -loglik no espaço livre por diferenças centrais do gradiente analítico."""
    X = aj.X.to_numpy()
    k = len(aj.theta)
    H = np.empty((k, k))
    for i in range(k):
        h = 1e-5 * max(1.0, abs(aj.theta[i]))
        tp, tm = aj.theta.copy(), aj.theta.copy()
        tp[i] += h; tm[i] -= h
        H[:, i] = (_neg_ll_grad(tp, aj.spec, aj.l, X)[1] - _neg_ll_grad(tm, aj.spec, aj.l, X)[1]) / (2 * h)
    return 0.5 * (H + H.T)


def erros_padrao_delta(aj: "Ajuste") -> dict:
    """Erros-padrão pela inversa da Hessiana no espaço livre + método delta."""
    H = hessiana(aj)
    try:
        cov = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(H)
    diag = np.diag(cov)
    diag = np.where(diag > 0, diag, np.nan)
    nomes = nomes_parametros(aj.spec, aj.colunas)
    jac = []
    for nome, th in zip(nomes, aj.theta):
        if nome in ("beta", "phi"):
            s_ = _logistic(th); jac.append(s_ * (1 - s_))
        elif nome in ("alpha", "kappa", "alpha_psi", "nu"):
            jac.append(math.exp(th))
        elif nome == "rho":
            jac.append(1 - math.tanh(th) ** 2)
        else:
            jac.append(1.0)
    ep = np.sqrt(diag) * np.abs(jac)
    aj.hessiana_ok = bool(np.all(np.linalg.eigvalsh(H) > 0))
    return dict(zip(nomes, ep))


def tabela_parametros(aj: Ajuste) -> pd.DataFrame:
    nomes = nomes_parametros(aj.spec, aj.colunas)
    p = aj.p
    vals = []
    for nome in nomes[: len(nomes) - len(aj.colunas)]:
        vals.append(p[nome])
    vals += list(p["gamma"])
    df = pd.DataFrame({"parametro": nomes, "estimativa": vals})
    df["erro_padrao"] = df["parametro"].map(aj.ep) if aj.ep else np.nan
    df["z"] = df["estimativa"] / df["erro_padrao"]
    regs = df["parametro"].isin(aj.colunas)
    df["efeito_pct"] = np.where(regs, np.expm1(df["estimativa"]) * 100, np.nan)
    return df


# --------------------------------------------------------------------------- previsão (SMC)

@dataclass
class Estado:
    """Estado preditivo para a próxima data não observada."""
    mu: float
    psi: float
    f: float
    proxima: pd.Timestamp


class AdaptadorGAS:
    """Implementa fit / simulate / advance no formato do framework da issue #5 (Carlos).
    Parâmetros fixos dentro de cada teste; o estado é atualizado com cada observação."""

    def __init__(self, spec: Spec, outliers_auto: bool = True, limiar: float = 3.0, n_inicios: int = 4):
        self.spec, self.outliers_auto, self.limiar, self.n_inicios = spec, outliers_auto, limiar, n_inicios
        self.ajustes = []   # guarda (antes, depois) de cada estimação para relatório

    def fit(self, y: pd.Series):
        from gas_interface import GASFit

        aj0 = ajustar(y, self.spec, n_inicios=self.n_inicios)
        aj = aj0
        if self.outliers_auto:
            r = aj0.residuos_quantilicos()
            datas_out = tuple(aj0.datas[np.abs(r) > self.limiar])
            if datas_out:
                aj = ajustar(y, self.spec, outliers=datas_out, inicial=aj0.p, n_inicios=2)
        aj.ep = erros_padrao_delta(aj)
        self.ajustes.append((aj0, aj))
        mu, psi, f = aj.filtrado["estado"]
        fit = GASFit(observed=y, mean=np.exp(aj.filtrado["m"]), variance=(np.exp(aj.filtrado["m"]) * aj.filtrado["sigma"]) ** 2,
                     pit=aj.pit(), parameters={"ajuste": aj}, loglik=aj.loglik_y,
                     final_state=Estado(mu, psi, f, y.index[-1] + pd.Timedelta(days=1)), distribution=self.spec.nome)
        return fit.validate()

    @staticmethod
    def _x(aj: Ajuste, datas: pd.DatetimeIndex) -> np.ndarray:
        X = regressores(datas, aj.spec.K, aj.fim_treino, aj.outliers)
        return X[aj.colunas].to_numpy() @ aj.p["gamma"]

    def simulate(self, fit, future_dates, n_paths, rng):
        aj: Ajuste = fit.parameters["ajuste"]
        est: Estado = fit.final_state
        assert future_dates[0] == est.proxima, "a simulação deve começar na próxima data não observada"
        p, spec = aj.p, aj.spec
        xb = self._x(aj, future_dates)
        mu = np.full(n_paths, est.mu)
        psi = np.full(n_paths, est.psi)
        f = np.full(n_paths, est.f)
        out = np.empty((n_paths, len(future_dates)))
        c_mu = (1 - p["beta"]) * p["mubar"]
        c_f = (1 - p["phi"]) * p["log_sigma"]
        nu = p["nu"]
        for j in range(len(future_dates)):
            sig = np.exp(f)
            eps = rng.standard_t(nu, n_paths) if spec.dist == "t" else rng.standard_normal(n_paths)
            e = sig * eps
            out[:, j] = np.exp(mu + psi + xb[j] + e)
            w = eps * eps
            if spec.dist == "t":
                s = (1 + 3 / nu) * e / (1 + w / nu)
                sf = (nu + 3) / (2 * nu) * ((nu + 1) * w / (nu + w) - 1)
            else:
                s = e
                sf = 0.5 * (w - 1)
            mu = c_mu + p["beta"] * mu + p["alpha"] * s
            psi = p["rho"] * psi + p["alpha_psi"] * s
            if spec.escala == "dinamica":
                f = c_f + p["phi"] * f + p["kappa"] * sf
        return out

    def densidade_1passo(self, fit):
        """Média (log), escala e cdf padronizada da previsão 1 passo (analítica)."""
        aj: Ajuste = fit.parameters["ajuste"]
        est: Estado = fit.final_state
        m = est.mu + est.psi + self._x(aj, pd.DatetimeIndex([est.proxima]))[0]
        return m, math.exp(est.f)

    def advance(self, fit, date, observed):
        aj: Ajuste = fit.parameters["ajuste"]
        est: Estado = fit.final_state
        assert date == est.proxima
        p = aj.p
        m = est.mu + est.psi + self._x(aj, pd.DatetimeIndex([date]))[0]
        sig = math.exp(est.f)
        e = math.log(observed) - m
        w = e * e / (sig * sig)
        nu = p["nu"]
        if aj.spec.dist == "t":
            s = (1 + 3 / nu) * e / (1 + w / nu)
            sf = (nu + 3) / (2 * nu) * ((nu + 1) * w / (nu + w) - 1)
        else:
            s, sf = e, 0.5 * (w - 1)
        mu = (1 - p["beta"]) * p["mubar"] + p["beta"] * est.mu + p["alpha"] * s
        psi = p["rho"] * est.psi + p["alpha_psi"] * s
        f = est.f
        if aj.spec.escala == "dinamica":
            f = (1 - p["phi"]) * p["log_sigma"] + p["phi"] * est.f + p["kappa"] * sf
        return replace(fit, final_state=Estado(mu, psi, f, date + pd.Timedelta(days=1)))
