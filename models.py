"""Hillslope Link Model (HLM) right-hand-side definitions.

Every model is registered in :data:`MODELS` by name, so the notebook can pick
and test any of them interchangeably::

    from models import MODELS, get_model
    model = get_model("TopLayer")
    sol = solve_ivp(model.dydt, ..., args=(params, global_params, forcing))

Adding a new model
------------------
Each model is built from a *flux function* and a *RHS function*:

* ``fluxes(t, y, params, global_params, forcing) -> dict``
      returns every internal flux/rate (q_pl, q_pt, q_ts, q_sl, evaporation,
      k_t, ...). This is the single source of truth.
* ``dydt(t, y, params, global_params, forcing, parents_q=0, parents_qb=0)``
      assembles dy/dt from those fluxes; this is what ``solve_ivp`` integrates.

Register the pair with :func:`register_model`. Because the RHS and the flux
extractor share the same flux function, the post-run flux analysis is always
consistent with the integrated solution. Use :func:`flux_timeseries` to evaluate
the fluxes over a whole solution.

RHS contract
------------
* ``t``              : time [min] (used to sample the forcing)
* ``y``              : state vector, length ``dim``
* ``params``         : per-link params from the model's ``precalc``
                       (``setup.precalculations_*``)
                       -> [L, A_h, invtau, k_2, k_i, c_1, c_2]
* ``global_params``  : global parameter vector (see setup docstring)
* ``forcing``        : callable ``forcing(t) -> (rain_mm_hr, epot_mm_month)``
                       or a 2-tuple of constants
* ``parents_q``      : summed upstream channel discharge [m^3/s]
* ``parents_qb``     : summed upstream base flow         [m^3/s]

Flux dict keys (TopLayer), all hillslope rates in [m/min]
---------------------------------------------------------
    rain_in : rainfall reaching ponded storage  (rain_mm_hr * c_1)
    e_p, e_t, e_s : evaporation from ponded / top / sub-surface
    k_t     : effective infiltration coefficient        [1/min]
    q_pl    : ponded   -> channel
    q_pt    : ponded   -> top layer
    q_ts    : top      -> sub-surface
    q_sl    : sub-sfc  -> channel
    q_out   : hillslope outflow (q_pl + q_sl) * c_2   [m^3/s]
"""

from dataclasses import dataclass
from typing import Callable, Tuple, Optional

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gammaincc

from setup import (
    precalculations_toplayer, precalculations_crb3, precalculations_basic,
    precalculations_constant_runoff,
    GLOBAL_PARAMS_TOPLAYER, GLOBAL_PARAMS_CRB3, GLOBAL_PARAMS_NZV1,
    GLOBAL_PARAMS_CONSTANT_RUNOFF, GLOBAL_PARAMS_XINANJIANG,
    GLOBAL_PARAMS_TANK_SMA, GLOBAL_PARAMS_SMAR, GLOBAL_PARAMS_HILLSLOPE,
    GLOBAL_PARAMS_SUSANNAH1, GLOBAL_PARAMS_SUSANNAH2, GLOBAL_PARAMS_TOPMODEL,
    GLOBAL_PARAMS_PLATEAU,
)


# ----------------------------------------------------------------------------
# Model registry
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class HLMModel:
    """Metadata + right-hand side (+ optional flux extractor) for one variant.

    The fields after ``fluxes`` make a model runnable by :func:`simulate` (and
    therefore by the web app, see ``app.py``); a model is "runnable" when
    ``precalc``, ``default_params``, ``y0`` and ``streamflow`` are all set.
    """
    name: str
    dydt: Callable
    dim: int
    state_names: Tuple[str, ...]
    description: str = ""
    fluxes: Optional[Callable] = None     # fluxes(t, y, params, gp, forcing) -> dict
    precalc: Optional[Callable] = None    # precalc(L, A_h, A_i, gp) -> params
    param_names: Tuple[Tuple[str, str], ...] = ()   # (name, unit) per gp index
    default_params: Optional[Tuple[float, ...]] = None
    y0: Optional[Tuple[float, ...]] = None          # default initial state
    storages: Tuple[str, ...] = ()        # state names that are storages [m]
    streamflow: Optional[str] = None      # state name or flux key, [m^3/s]
    # Equations, for display (the app's "Equations" view):
    #   balance   : {storage: (inflow flux keys, outflow flux keys)}
    #   flux_eqs  : {flux key: (LaTeX symbol, LaTeX right-hand side)}
    #   extra_eqs : ((LaTeX lhs, LaTeX rhs), ...) definitions / routing
    balance: Optional[dict] = None
    flux_eqs: Optional[dict] = None
    extra_eqs: Tuple[Tuple[str, str], ...] = ()
    #   diagram   : {flux key: (from, to) or None}, overrides of flow_edges()
    diagram: Optional[dict] = None

    @property
    def runnable(self):
        return None not in (self.precalc, self.default_params, self.y0,
                            self.streamflow)


MODELS = {}


def register_model(name, dim, state_names, description="", fluxes=None,
                   precalc=None, param_names=(), default_params=None, y0=None,
                   storages=(), streamflow=None, balance=None,
                   flux_eqs=None, extra_eqs=(), diagram=None):
    """Decorator: register a dydt function as a named model.

    ``fluxes`` is an optional companion function returning a dict of internal
    fluxes for the same state; if given, :func:`flux_timeseries` can reconstruct
    the fluxes over a solution. The remaining keywords are documented on
    :class:`HLMModel`.
    """
    if default_params is not None and len(param_names) != len(default_params):
        raise ValueError(f"{name}: param_names and default_params differ in length")
    if y0 is not None and len(y0) != dim:
        raise ValueError(f"{name}: y0 must have length dim={dim}")

    def deco(fn):
        MODELS[name] = HLMModel(
            name=name, dydt=fn, dim=dim,
            state_names=tuple(state_names), description=description,
            fluxes=fluxes, precalc=precalc,
            param_names=tuple(param_names),
            default_params=None if default_params is None
                           else tuple(float(v) for v in default_params),
            y0=None if y0 is None else tuple(float(v) for v in y0),
            storages=tuple(storages), streamflow=streamflow,
            balance=balance, flux_eqs=flux_eqs, extra_eqs=tuple(extra_eqs),
            diagram=diagram,
        )
        return fn
    return deco


# Source / sink nodes of the flow diagram (LOSS: water leaving the hillslope
# other than to the channel or the air, e.g. deep groundwater recharge).
RAIN, ET, CHANNEL, LOSS = "Rain", "ET", "Channel", "Deep loss"


def flow_edges(model):
    """Flow-diagram edges ``[(flux_key, from, to), ...]`` derived from ``balance``.

    A flux leaving one storage and entering another links the two. A flux that
    only enters storages comes from ``RAIN``; one that only leaves goes to
    ``ET`` if its key starts with ``e`` (evaporation), else to ``CHANNEL``.
    ``model.diagram`` overrides single fluxes (``None`` hides one), for flows
    the balance alone cannot place, such as a flux split between two targets.
    """
    src, dst = {}, {}
    for storage, (ins, outs) in model.balance.items():
        for k in ins:
            dst[k] = storage
        for k in outs:
            src[k] = storage
    edges = {}
    for k in list(src) + [k for k in dst if k not in src]:
        default_sink = ET if k.startswith("e") else CHANNEL
        edges[k] = (src.get(k, RAIN), dst.get(k, default_sink))
    edges.update(model.diagram or {})
    return [(k, a, b) for k, ab in edges.items() if ab is not None
            for a, b in [ab]]


def get_model(name):
    """Look up a registered model by name (raises if unknown)."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {list(MODELS)}")
    return MODELS[name]


def flux_timeseries(model, t, y, params, global_params, forcing):
    """Evaluate a model's fluxes at every time point of a solution.

    Parameters
    ----------
    model : HLMModel
        A model with a non-None ``fluxes`` companion.
    t : array_like, shape (N,)
        Times [min] (e.g. ``sol.t``).
    y : array_like, shape (dim, N)
        States, one column per time (e.g. ``sol.y``).
    params, global_params, forcing :
        Same objects passed to the integration.

    Returns
    -------
    dict[str, numpy.ndarray]
        One array of shape (N,) per flux key. The set of keys is whatever the
        model's ``fluxes`` function returns.
    """
    if model.fluxes is None:
        raise ValueError(f"model {model.name!r} has no flux function registered")
    t = np.atleast_1d(np.asarray(t, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))
    if y.shape[0] != model.dim and y.shape[1] == model.dim:
        y = y.T                                   # accept (N, dim) too
    n = t.size
    out = {}
    for k in range(n):
        f = model.fluxes(t[k], y[:, k], params, global_params, forcing)
        for key, val in f.items():
            if key not in out:
                out[key] = np.empty(n)
            out[key][k] = val
    return out


def simulate(model, L, A_h, A_i, forcing, t_end, global_params=None, y0=None,
             t_eval=None):
    """Run one single-link simulation of a runnable model.

    Parameters
    ----------
    model : HLMModel
    L, A_h, A_i : channel length [m], hillslope area [m^2], upstream area [km^2]
    forcing : ArrayForcing or 2-tuple (see RHS contract)
    t_end : float, simulation length [min]
    global_params, y0 : override the model's defaults if given
    t_eval : times [min] at which to store the solution

    Returns
    -------
    dict with ``t`` [min], ``y`` (dim, N), ``fluxes`` (dict of arrays) and
    ``q`` (streamflow [m^3/s], shape (N,)).
    """
    if not model.runnable:
        raise ValueError(f"model {model.name!r} is missing simulation metadata")
    gp = np.array(model.default_params if global_params is None else global_params,
                  dtype=float)
    y0 = np.array(model.y0 if y0 is None else y0, dtype=float)
    params = model.precalc(L, A_h, A_i, gp)

    sol = solve_ivp(model.dydt, (0.0, t_end), y0, args=(params, gp, forcing),
                    method="LSODA", rtol=1e-6, atol=1e-9, max_step=30.0,
                    t_eval=t_eval)
    if not sol.success:
        raise RuntimeError(f"{model.name}: {sol.message}")

    f = flux_timeseries(model, sol.t, sol.y, params, gp, forcing)
    if model.streamflow in model.state_names:
        q = sol.y[model.state_names.index(model.streamflow)]
    else:
        q = f[model.streamflow]
    return {"t": sol.t, "y": sol.y, "fluxes": f, "q": q}


def route_channel(t, q_in, v_0, lambda_1, lambda_2, L, A_i, q0=None):
    """Route a hillslope outflow through the HLM non-linear channel reservoir.

    Solves asynch's channel equation
    ``dq/dt = invtau * q**lambda_1 * (-q + q_in(t))`` with
    ``invtau = 60 v_0 A_i**lambda_2 / ((1 - lambda_1) L)``.

    Parameters
    ----------
    t : array_like, shape (N,)
        Times [min]; ``q_in`` is interpolated linearly between them.
    q_in : array_like, shape (N,)
        Inflow to the channel [m^3/s], e.g. a model's ``q_out``.
    v_0 : float, channel reference velocity [m/s]
    lambda_1, lambda_2 : float, discharge and area exponents [-]
    L : float, channel length the water travels [m]
    A_i : float, upstream area [km^2]
    q0 : float, initial discharge [m^3/s]; defaults to ``q_in[0]``
        (steady state), floored at 1e-6 so ``q**lambda_1`` is not stuck at 0.

    Returns
    -------
    numpy.ndarray, shape (N,) : routed discharge [m^3/s] at ``t``.
    """
    t = np.asarray(t, dtype=float)
    q_in = np.asarray(q_in, dtype=float)
    invtau = 60.0 * v_0 * A_i ** lambda_2 / ((1.0 - lambda_1) * L)   # [1/min]
    q0 = max(q_in[0] if q0 is None else q0, 1e-6)

    def rhs(tt, q):
        qq = max(q[0], 1e-9)
        return [invtau * qq ** lambda_1 * (-qq + np.interp(tt, t, q_in))]

    sol = solve_ivp(rhs, (t[0], t[-1]), [q0], t_eval=t, method="LSODA",
                    rtol=1e-6, atol=1e-9, max_step=10.0)
    if not sol.success:
        raise RuntimeError(f"channel routing: {sol.message}")
    return sol.y[0]


def _read_forcing(forcing, t):
    """Sample forcing at time t and convert e_pot to [m/min]."""
    rain_mm_hr, epot_mm_month = forcing(t) if callable(forcing) else forcing
    e_pot = epot_mm_month * (1e-3 / (30.0 * 24.0 * 60.0))   # mm/month -> m/min
    return rain_mm_hr, e_pot


def _evaporation(s_p, s_t, s_s, e_pot, S_L, h_b):
    """Evaporation partitioning of the TopLayer model (asynch 254/255)."""
    Corr = s_p + s_t / S_L + s_s / (h_b - S_L)
    if e_pot > 0.0 and Corr > 1e-12:
        e_p = s_p * e_pot / Corr
        e_t = s_t / S_L * e_pot / Corr
        e_s = s_s / (h_b - S_L) * e_pot / Corr
        return e_p, e_t, e_s
    return 0.0, 0.0, 0.0


# ----------------------------------------------------------------------------
# TopLayer -- asynch 254/255 hillslope: ponded / top layer / sub-surface
# ----------------------------------------------------------------------------
# Hillslope part of asynch model 255 (254 with a non-linear sub-surface ->
# channel release). The channel (q) and baseflow (q_b) routing states and
# their parameters (v_0, lambda_1, lambda_2, v_B) are not part of this model.
def fluxes_toplayer(t, y, params, global_params, forcing):
    k_3      = global_params[1]     # [1/min]
    h_b      = global_params[3]     # [m]
    S_L      = global_params[4]     # [m]
    A        = global_params[5]
    B        = global_params[6]
    exponent = global_params[7]
    Ss_max   = global_params[8]     # [m]
    Ss_min   = global_params[9]     # [m]
    Ss_coef  = global_params[10]    # [1/min]
    Ss_exp   = global_params[11]    # [1/m]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_p, s_t, s_s = y[0], y[1], y[2]

    e_p, e_t, e_s = _evaporation(s_p, s_t, s_s, e_pot, S_L, h_b)

    # saturation-excess infiltration into the top layer
    pow_term = (1.0 - s_t / S_L) ** exponent if (1.0 - s_t / S_L) > 0.0 else 0.0
    k_t = (A + B * pow_term) * k_2

    # non-linear sub-surface -> channel release
    q_sl = 0.0
    if s_s > Ss_min:
        q_sl = k_3 * s_s
    if s_s > Ss_max:
        q_sl += Ss_coef * (s_s - Ss_max) * np.exp(Ss_exp * (s_s - Ss_max))

    q_pl = k_2 * s_p
    return {
        "rain_in": rain_mm_hr * c_1,
        "e_p": e_p, "e_t": e_t, "e_s": e_s,
        "k_t": k_t,
        "q_pl": q_pl,               # ponded  -> channel
        "q_pt": k_t * s_p,          # ponded  -> top
        "q_ts": k_i * s_t,          # top     -> sub-surface
        "q_sl": q_sl,               # sub-sfc -> channel
        "q_out": (q_pl + q_sl) * c_2,               # hillslope outflow [m^3/s]
    }


@register_model(
    "TopLayer", dim=3,
    state_names=("s_p", "s_t", "s_s"),
    description="Top Layer (asynch 254/255 hillslope): ponded / top-layer / "
                "sub-surface storages with saturation-excess infiltration and "
                "a non-linear sub-surface release. Streamflow is the 'q_out' "
                "flux [m^3/s].",
    fluxes=fluxes_toplayer,
    precalc=precalculations_toplayer,
    param_names=(("v_h", "m/s"), ("k_3", "1/min"), ("k_I_factor", "-"),
                 ("h_b", "m"), ("S_L", "m"), ("A", "-"), ("B", "-"),
                 ("exponent", "-"), ("Ssmax", "m"), ("Ssmin", "m"),
                 ("Ss_coef", "1/min"), ("Ss_exp", "1/m")),
    default_params=GLOBAL_PARAMS_TOPLAYER,
    y0=(0.0, 0.05, 0.20),
    storages=("s_p", "s_t", "s_s"), streamflow="q_out",
    balance={
        "s_p": (("rain_in",), ("q_pl", "q_pt", "e_p")),
        "s_t": (("q_pt",),    ("q_ts", "e_t")),
        "s_s": (("q_ts",),    ("q_sl", "e_s")),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "e_p":     (r"E_p",     r"\frac{S_p}{C}\,E_{pot}"),
        "e_t":     (r"E_t",     r"\frac{S_t / S_L}{C}\,E_{pot}"),
        "e_s":     (r"E_s",     r"\frac{S_s / (h_b - S_L)}{C}\,E_{pot}"),
        "k_t":     (r"k_t",     r"k_2\left(A + B\left(1 - \frac{S_t}{S_L}\right)^{\text{exponent}}\right)"),
        "q_pl":    (r"q_{pl}",  r"k_2\,S_p"),
        "q_pt":    (r"q_{pt}",  r"k_t\,S_p"),
        "q_ts":    (r"q_{ts}",  r"k_i\,S_t"),
        "q_sl":    (r"q_{sl}",  r"""\begin{cases}
            0 & S_s \le S_{s,min} \\
            k_3\,S_s & S_{s,min} < S_s \le S_{s,max} \\
            k_3\,S_s + c_s\,(S_s - S_{s,max})\,e^{\eta_s (S_s - S_{s,max})} & S_s > S_{s,max}
            \end{cases}"""),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pl} + q_{sl})"),
    },
    extra_eqs=(
        (r"C",            r"S_p + \frac{S_t}{S_L} + \frac{S_s}{h_b - S_L}"),
        (r"k_2",          r"60\,v_h\,\frac{L}{A_h}"),
        (r"k_i",          r"k_{I,\text{factor}}\;k_2"),
        (r"c_s,\ \eta_s", r"\text{Ss\_coef},\ \text{Ss\_exp}"),
        (r"c_1,\ c_2",    r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
)
def model_toplayer(t, y, params, global_params, forcing,
                   parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_toplayer(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = f["rain_in"] - f["q_pl"] - f["q_pt"] - f["e_p"]     # s_p
    ans[1] = f["q_pt"] - f["q_ts"] - f["e_t"]                    # s_t
    ans[2] = f["q_ts"] - f["q_sl"] - f["e_s"]                    # s_s
    return ans


# ----------------------------------------------------------------------------
# Collie River Basin 3 (MARRMoT-style) -- soil / ponded / groundwater storages
# ----------------------------------------------------------------------------
# Smoothing of the saturation-excess threshold (MARRMoT smoothThreshStorage).
CRB3_SMOOTH_R = 0.01
CRB3_SMOOTH_E = 5.0


SMOOTH_EXCESS_EQ = (
    r"\sigma(S, S_{max})",
    r"\left[1 + \exp\left(-\frac{S - S_{max} + r\,e\,S_{max}}{r\,S_{max}}\right)\right]^{-1}"
    rf",\quad r = {CRB3_SMOOTH_R:g},\ e = {CRB3_SMOOTH_E:g}",
)


def _smooth_excess(S, Smax, r=CRB3_SMOOTH_R, e=CRB3_SMOOTH_E):
    """Fraction (0..1) of input that becomes excess as S approaches Smax."""
    x = (S - Smax + r * e * Smax) / (r * Smax)
    x = min(max(x, -50.0), 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def fluxes_crb3(t, y, params, global_params, forcing):
    A      = global_params[0]
    B      = global_params[1]
    lam    = global_params[2]
    Ssmax  = global_params[3]       # [m]
    Sfc    = global_params[4] * Ssmax   # fraction -> [m]
    M      = global_params[5]
    A2     = global_params[6]
    B2     = global_params[7]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_s, s_p, s_g = max(y[1], 0.0), max(y[2], 0.0), max(y[3], 0.0)

    P = rain_mm_hr * c_1

    # evaporation: bare soil and vegetation
    e_b = s_s / Ssmax * (1.0 - M) * e_pot
    e_v = M * e_pot if s_s > Sfc else s_s / Sfc * M * e_pot

    # saturation excess -> ponded storage
    q_sp = P * _smooth_excess(s_s, Ssmax)

    # drainage above field capacity, split to groundwater / channel
    q_ss = A * (s_s - Sfc) ** B if s_s > Sfc else 0.0
    q_sg = lam * q_ss
    q_sL = (1.0 - lam) * q_ss

    q_pL = k_2 * s_p
    q_gL = A2 * s_g ** B2

    return {
        "rain_in": P,
        "e_b": e_b, "e_v": e_v,
        "q_sp": q_sp, "q_ss": q_ss, "q_sg": q_sg, "q_sL": q_sL,
        "q_pL": q_pL, "q_gL": q_gL,
        "q_out": (q_pL + q_gL + q_sL) * c_2,    # hillslope outflow [m^3/s]
    }


@register_model(
    "CRB3", dim=4,
    state_names=("Q", "s_s", "s_p", "s_g"),
    description="Collie River Basin 3: soil (Ss), ponded (Sp) and groundwater "
                "(Sg) storages. Q is cumulative runoff [m]; streamflow is the "
                "'q_out' flux [m^3/s].",
    fluxes=fluxes_crb3,
    precalc=precalculations_crb3,
    param_names=(("A", "m^(1-B)/min"), ("B", "-"), ("lambda", "-"),
                 ("Ssmax", "m"), ("Sfc", "-"), ("M", "-"),
                 ("A2", "m^(1-B2)/min"), ("B2", "-"), ("v_h", "m/s")),
    # setup defaults with the notebook's non-stiff A and B2
    default_params=np.r_[1e-3, GLOBAL_PARAMS_CRB3[1:7], 1.0, GLOBAL_PARAMS_CRB3[8]],
    y0=(0.0, 0.05, 0.0, 0.001),
    storages=("s_s", "s_p", "s_g"), streamflow="q_out",
    balance={
        "s_s": (("rain_in",), ("e_v", "e_b", "q_sp", "q_ss")),
        "s_p": (("q_sp",),    ("q_pL",)),
        "s_g": (("q_sg",),    ("q_gL",)),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "e_v":     (r"E_v",     r"\begin{cases} M\,E_{pot} & S_s > S_{fc} \\ \frac{S_s}{S_{fc}}\,M\,E_{pot} & \text{otherwise} \end{cases}"),
        "e_b":     (r"E_b",     r"\frac{S_s}{S_{s,max}}\,(1 - M)\,E_{pot}"),
        "q_sp":    (r"q_{sp}",  r"P\,\sigma(S_s, S_{s,max})"),
        "q_ss":    (r"q_{ss}",  r"\begin{cases} A\,(S_s - S_{fc})^{B} & S_s > S_{fc} \\ 0 & \text{otherwise} \end{cases}"),
        "q_sg":    (r"q_{sg}",  r"\lambda\,q_{ss}"),
        "q_sL":    (r"q_{sL}",  r"(1 - \lambda)\,q_{ss}"),
        "q_pL":    (r"q_{pL}",  r"k_2\,S_p"),
        "q_gL":    (r"q_{gL}",  r"A_2\,S_g^{B_2}"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pL} + q_{gL} + q_{sL})"),
    },
    extra_eqs=(
        (r"S_{fc}", r"\text{Sfc}\cdot S_{s,max}"),
        SMOOTH_EXCESS_EQ,
        (r"k_2", r"60\,v_h\,\frac{L}{A_h}"),
        (r"\frac{dQ}{dt}", r"q_{pL} + q_{gL} + q_{sL}\quad \text{(cumulative runoff)}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # q_ss leaves Ss but is split: q_sg -> Sg and q_sL -> channel.
    diagram={"q_ss": None, "q_sg": ("s_s", "s_g"), "q_sL": ("s_s", CHANNEL)},
)
def model_crb3(t, y, params, global_params, forcing,
               parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: Q is not routed in this model.
    f = fluxes_crb3(t, y, params, global_params, forcing)
    ans = np.zeros(4)
    ans[0] = f["q_pL"] + f["q_gL"] + f["q_sL"]                          # Q
    ans[1] = f["rain_in"] - f["e_v"] - f["e_b"] - f["q_sp"] - f["q_ss"]  # Ss
    ans[2] = f["q_sp"] - f["q_pL"]                                      # Sp
    ans[3] = f["q_sg"] - f["q_gL"]                                      # Sg
    return ans


# ----------------------------------------------------------------------------
# New Zealand V1 -- soil-matrix (Sm) / ponded (Sp) storages
# ----------------------------------------------------------------------------
def fluxes_nzv1(t, y, params, global_params, forcing):
    S_fc  = global_params[0]        # [m]
    S_max = global_params[1]        # [m]
    V_p   = global_params[2]        # [m/s]
    V_s   = global_params[3]        # [m/s]
    V_b   = global_params[4]        # [m/s]
    a_p   = global_params[5]
    a_s   = global_params[6]
    a_b   = global_params[7]
    M     = global_params[8]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_m, s_p = max(y[1], 0.0), max(y[2], 0.0)

    P = rain_mm_hr * c_1

    # release coefficients from hillslope geometry
    K_p = L / A_h * V_p * 60.0
    K_s = L / A_h * V_s * 60.0
    K_b = L / A_h * V_b * 60.0

    # evaporation: vegetation and bare soil
    e_v = M * e_pot if s_m > S_fc else s_m / S_fc * M * e_pot
    e_b = s_m / S_max * (1.0 - M) * e_pot

    # saturation excess -> ponded storage
    q_mp = P * _smooth_excess(s_m, S_max)

    q_pL = K_p * s_p ** a_p
    q_sL = K_s * (s_m - S_fc) ** a_s if s_m > S_fc else 0.0
    q_bL = K_b * s_m ** a_b

    return {
        "rain_in": P,
        "e_v": e_v, "e_b": e_b,
        "q_mp": q_mp, "q_pL": q_pL, "q_sL": q_sL, "q_bL": q_bL,
        "q_out": (q_pL + q_sL + q_bL) * c_2,    # hillslope outflow [m^3/s]
    }


@register_model(
    "NewZealandV1", dim=3,
    state_names=("Q", "s_m", "s_p"),
    description="New Zealand V1: soil-matrix (Sm) and ponded (Sp) storages. "
                "Q is cumulative runoff [m]; streamflow is the 'q_out' flux "
                "[m^3/s].",
    fluxes=fluxes_nzv1,
    precalc=precalculations_basic,
    param_names=(("S_fc", "m"), ("S_max", "m"), ("V_p", "m/s"),
                 ("V_s", "m/s"), ("V_b", "m/s"), ("a_p", "-"), ("a_s", "-"),
                 ("a_b", "-"), ("M", "-")),
    default_params=GLOBAL_PARAMS_NZV1, y0=(0.0, 0.05, 0.0),
    storages=("s_m", "s_p"), streamflow="q_out",
    balance={
        "s_m": (("rain_in",), ("e_v", "e_b", "q_mp", "q_sL", "q_bL")),
        "s_p": (("q_mp",),    ("q_pL",)),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "e_v":     (r"E_v",     r"\begin{cases} M\,E_{pot} & S_m > S_{fc} \\ \frac{S_m}{S_{fc}}\,M\,E_{pot} & \text{otherwise} \end{cases}"),
        "e_b":     (r"E_b",     r"\frac{S_m}{S_{max}}\,(1 - M)\,E_{pot}"),
        "q_mp":    (r"q_{mp}",  r"P\,\sigma(S_m, S_{max})"),
        "q_pL":    (r"q_{pL}",  r"K_p\,S_p^{a_p}"),
        "q_sL":    (r"q_{sL}",  r"\begin{cases} K_s\,(S_m - S_{fc})^{a_s} & S_m > S_{fc} \\ 0 & \text{otherwise} \end{cases}"),
        "q_bL":    (r"q_{bL}",  r"K_b\,S_m^{a_b}"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pL} + q_{sL} + q_{bL})"),
    },
    extra_eqs=(
        (r"K_p,\ K_s,\ K_b", r"60\,\frac{L}{A_h}\,V_p,\quad 60\,\frac{L}{A_h}\,V_s,\quad 60\,\frac{L}{A_h}\,V_b"),
        SMOOTH_EXCESS_EQ,
        (r"\frac{dQ}{dt}", r"q_{pL} + q_{sL} + q_{bL}\quad \text{(cumulative runoff)}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
)
def model_nzv1(t, y, params, global_params, forcing,
               parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: Q is not routed in this model.
    f = fluxes_nzv1(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = f["q_pL"] + f["q_sL"] + f["q_bL"]                          # Q
    ans[1] = (f["rain_in"] - f["e_v"] - f["e_b"] - f["q_mp"]
              - f["q_sL"] - f["q_bL"])                                  # Sm
    ans[2] = f["q_mp"] - f["q_pL"]                                      # Sp
    return ans


# ----------------------------------------------------------------------------
# ConstantRunoff -- asynch 190 hillslope (UMN_HLM_Coupled model_ConstantRunoff)
# ----------------------------------------------------------------------------
# Port of runoff/src/models/model_ConstantRunoff.hpp. The C++ model computes
# PET from t2m with Oudin; here PET comes from the forcing like every other
# playground model.
def fluxes_constant_runoff(t, y, params, global_params, forcing):
    rc  = global_params[0]
    v_g = global_params[2]          # [m/s]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_p, s_a = max(y[0], 0.0), max(y[1], 0.0)

    P = rain_mm_hr * c_1
    k_3 = v_g * L / A_h * 60.0      # baseflow rate [1/min]

    # asynch 190: PET shared in proportion to storage
    e_p = e_a = 0.0
    if e_pot > 0.0:
        C_p = s_p / e_pot
        C_a = s_a / e_pot
        C_T = C_p + C_a
        corr = 1.0 / C_T if C_T > 1.0 else 1.0
        e_p = corr * C_p * e_pot
        e_a = corr * C_a * e_pot

    q_pl = k_2 * s_p
    q_al = k_3 * s_a

    return {
        "rain_in": P,
        "q_rp": rc * P, "q_ra": (1.0 - rc) * P,     # rain -> runoff / baseflow
        "e_p": e_p, "e_a": e_a,
        "q_pl": q_pl, "q_al": q_al,
        "q_out": (q_pl + q_al) * c_2,               # hillslope outflow [m^3/s]
    }


@register_model(
    "ConstantRunoff", dim=4,
    state_names=("s_p", "s_a", "surf_runoff", "total_runoff"),
    description="Constant runoff coefficient (asynch 190 hillslope): rain is "
                "split by rc between a fast runoff (s_p) and a slow baseflow "
                "(s_a) linear reservoir. Streamflow is the 'q_out' flux "
                "[m^3/s].",
    fluxes=fluxes_constant_runoff,
    precalc=precalculations_constant_runoff,
    param_names=(("rc", "-"), ("v_h", "m/s"), ("v_g", "m/s")),
    default_params=GLOBAL_PARAMS_CONSTANT_RUNOFF,
    y0=(0.0, 0.01, 0.0, 0.0),
    storages=("s_p", "s_a"), streamflow="q_out",
    balance={
        "s_p": (("q_rp",), ("q_pl", "e_p")),
        "s_a": (("q_ra",), ("q_al", "e_a")),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "q_rp":    (r"P_p",     r"r_c\,P"),
        "q_ra":    (r"P_a",     r"(1 - r_c)\,P"),
        "e_p":     (r"E_p",     r"S_p\,\min\left(1,\ \frac{E_{pot}}{S_p + S_a}\right)"),
        "e_a":     (r"E_a",     r"S_a\,\min\left(1,\ \frac{E_{pot}}{S_p + S_a}\right)"),
        "q_pl":    (r"q_{pl}",  r"k_2\,S_p"),
        "q_al":    (r"q_{al}",  r"k_3\,S_a"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pl} + q_{al})"),
    },
    extra_eqs=(
        (r"k_2,\ k_3", r"60\,v_h\,\frac{L}{A_h},\quad 60\,v_g\,\frac{L}{A_h}"),
        (r"\frac{d\,\text{surf\_runoff}}{dt}", r"q_{pl}\quad \text{(cumulative)}"),
        (r"\frac{d\,\text{total\_runoff}}{dt}", r"q_{pl} + q_{al}\quad \text{(cumulative)}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
)
def model_constant_runoff(t, y, params, global_params, forcing,
                          parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_constant_runoff(t, y, params, global_params, forcing)
    ans = np.zeros(4)
    ans[0] = f["q_rp"] - f["q_pl"] - f["e_p"]          # s_p
    ans[1] = f["q_ra"] - f["q_al"] - f["e_a"]          # s_a
    ans[2] = f["q_pl"]                                 # surf_runoff
    ans[3] = f["q_pl"] + f["q_al"]                     # total_runoff
    return ans


# ----------------------------------------------------------------------------
# Xinanjiang (MARRMoT m_28_xinanjiang_12p_4s) + ponded storage Sp
# ----------------------------------------------------------------------------
# Port of step_model_28 in FindBestModel/marrmot_models.py. MARRMoT's surface
# runoff QS = RS + RB is instantaneous; here it fills a ponded storage Sp that
# drains as q_pL = K_p * Sp^a_1. Rates kI, kG, cI, cG are given in 1/d.
PER_DAY = 1.0 / 1440.0              # 1/d -> 1/min


def fluxes_xinanjiang(t, y, params, global_params, forcing):
    Aim, a, b, Wmax, LM, c, Smax, Ex = global_params[0:8]
    kI, kG, cI, cG = np.asarray(global_params[8:12]) * PER_DAY   # [1/min]
    v_h, a_1 = global_params[12], global_params[13]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_w, s_f, s_i, s_g, s_p = (max(v, 0.0) for v in y[0:5])

    P = rain_mm_hr * c_1
    K_p = L / A_h * v_h * 60.0

    # tension water: rain on pervious area, double-parabolic runoff curve
    P_i = (1.0 - Aim) * P
    w = min(s_w / Wmax, 1.0)
    if w <= 0.5 - a:
        R = P_i * (0.5 - a) ** (1.0 - b) * w ** b
    else:
        R = P_i * (1.0 - (0.5 + a) ** (1.0 - b) * (1.0 - w) ** b)

    if s_w > LM:
        E = e_pot
    elif s_w >= c * LM:
        E = s_w / LM * e_pot
    elif s_w > 0.0:
        E = c * e_pot
    else:
        E = 0.0                     # guard: no evaporation from an empty store

    # free water: variable contributing area
    contrib = 1.0 - (1.0 - min(s_f / Smax, 1.0)) ** Ex
    R_S = R * contrib
    R_I = kI * s_f * contrib
    R_G = kG * s_f * contrib

    R_B = Aim * P                   # impervious runoff
    q_pL = K_p * s_p ** a_1
    Q_I = cI * s_i
    Q_G = cG * s_g

    return {
        "rain_in": P,
        "p_i": P_i, "r_b": R_B,
        "e_w": E, "r_w": R,
        "r_s": R_S, "r_i": R_I, "r_g": R_G,
        "q_pL": q_pL, "q_i": Q_I, "q_g": Q_G,
        "q_out": (q_pL + Q_I + Q_G) * c_2,      # hillslope outflow [m^3/s]
    }


@register_model(
    "Xinanjiang", dim=5,
    state_names=("s_w", "s_f", "s_i", "s_g", "s_p"),
    description="Xinanjiang (MARRMoT 28) with a ponded storage: tension water "
                "(s_w), free water (s_f), interflow (s_i) and baseflow (s_g) "
                "reservoirs; surface runoff RS + RB fills s_p, drained as "
                "K_p*Sp^a_1. Streamflow is the 'q_out' flux [m^3/s].",
    fluxes=fluxes_xinanjiang,
    precalc=precalculations_basic,
    param_names=(("Aim", "-"), ("a", "-"), ("b", "-"), ("Wmax", "m"),
                 ("LM", "m"), ("c", "-"), ("Smax", "m"), ("Ex", "-"),
                 ("kI", "1/d"), ("kG", "1/d"), ("cI", "1/d"), ("cG", "1/d"),
                 ("v_h", "m/s"), ("a_1", "-")),
    default_params=GLOBAL_PARAMS_XINANJIANG,
    y0=(0.05, 0.005, 0.001, 0.005, 0.0),
    storages=("s_w", "s_f", "s_i", "s_g", "s_p"), streamflow="q_out",
    balance={
        "s_w": (("p_i",),        ("e_w", "r_w")),
        "s_f": (("r_w",),        ("r_s", "r_i", "r_g")),
        "s_i": (("r_i",),        ("q_i",)),
        "s_g": (("r_g",),        ("q_g",)),
        "s_p": (("r_b", "r_s"),  ("q_pL",)),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "p_i":     (r"P_i",     r"(1 - A_{im})\,P"),
        "r_b":     (r"R_B",     r"A_{im}\,P"),
        "e_w":     (r"E",       r"\begin{cases} E_{pot} & S_w > L_M \\ \frac{S_w}{L_M}\,E_{pot} & c\,L_M \le S_w \le L_M \\ c\,E_{pot} & \text{otherwise} \end{cases}"),
        "r_w":     (r"R",       r"\begin{cases} P_i\,(0.5 - a)^{1-b}\,\left(\frac{S_w}{W_{max}}\right)^{b} & \frac{S_w}{W_{max}} \le 0.5 - a \\ P_i\left[1 - (0.5 + a)^{1-b}\left(1 - \frac{S_w}{W_{max}}\right)^{b}\right] & \text{otherwise} \end{cases}"),
        "r_s":     (r"R_S",     r"R\,\phi"),
        "r_i":     (r"R_I",     r"k_I\,S_f\,\phi"),
        "r_g":     (r"R_G",     r"k_G\,S_f\,\phi"),
        "q_pL":    (r"q_{pL}",  r"K_p\,S_p^{a_1}"),
        "q_i":     (r"Q_I",     r"c_I\,S_i"),
        "q_g":     (r"Q_G",     r"c_G\,S_g"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pL} + Q_I + Q_G)"),
    },
    extra_eqs=(
        (r"\phi", r"1 - \left(1 - \frac{S_f}{S_{max}}\right)^{E_x}\quad \text{(contributing area)}"),
        (r"K_p", r"60\,v_h\,\frac{L}{A_h}"),
        (r"k_I,\ k_G,\ c_I,\ c_G", r"\text{given in 1/d, used in 1/min}\ (\div 1440)"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
)
def model_xinanjiang(t, y, params, global_params, forcing,
                     parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_xinanjiang(t, y, params, global_params, forcing)
    ans = np.zeros(5)
    ans[0] = f["p_i"] - f["e_w"] - f["r_w"]                      # s_w
    ans[1] = f["r_w"] - f["r_s"] - f["r_i"] - f["r_g"]           # s_f
    ans[2] = f["r_i"] - f["q_i"]                                 # s_i
    ans[3] = f["r_g"] - f["q_g"]                                 # s_g
    ans[4] = f["r_b"] + f["r_s"] - f["q_pL"]                     # s_p
    return ans


# ----------------------------------------------------------------------------
# Tank Model - SMA (MARRMoT m_38_tank2_16p_5s)
# ----------------------------------------------------------------------------
# Port of step_model_38 in FindBestModel/marrmot_models.py, written for a
# continuous ODE solver:
#   * threshold outlets use the literal A*max(S - t, 0). MARRMoT's logistic
#     smoothing switches on at 0.95*t, where S - t < 0, so it gives negative
#     outflows just below each outlet;
#   * the evaporation cascade (E2 only once S1 is empty, E3 once S1 and S2
#     are, ...) and the capillary-rise limit use the ramp _tank_on(S) =
#     min(S/eps, 1) instead of hard switches the solver would chatter on. It
#     reaches 0 exactly at an empty tank, so storages cannot go negative (as
#     MARRMoT's own min(Ep, S/dt) evaporation limit).
# Tank outlets are linear reservoirs, so no extra ponded storage is needed.
TANK_EPS = 1e-4                     # on/off ramp width [m] (= 0.1 mm)


def _tank_on(S):
    """0 when storage S [m] is empty, rising linearly to 1 at TANK_EPS."""
    return min(max(S / TANK_EPS, 0.0), 1.0)


def fluxes_tank_sma(t, y, params, global_params, forcing):
    sm1, sm2 = global_params[0], global_params[1]                    # [m]
    k1, k2 = np.asarray(global_params[2:4]) * 1e-3 * PER_DAY          # mm/d -> m/min
    A0, A1, A2 = np.asarray(global_params[4:7]) * PER_DAY             # [1/min]
    t1, t2 = global_params[7], global_params[8]                      # [m]
    B0, B1 = np.asarray(global_params[9:11]) * PER_DAY
    t3 = global_params[11]
    C0, C1 = np.asarray(global_params[12:14]) * PER_DAY
    t4 = global_params[14]
    D1 = global_params[15] * PER_DAY

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    on1, on2, on3, on4 = (_tank_on(v) for v in (y[0], y[2], y[3], y[4]))
    s_1, x_s, s_2, s_3, s_4 = (max(v, 0.0) for v in y[0:5])

    P = rain_mm_hr * c_1

    # soil moisture: capillary rise S2 -> S1 and exchange S1 <-> Xs
    T1 = k1 * (1.0 - s_1 / sm1) * on2 if s_1 < sm1 else 0.0
    T2 = k2 * (min(s_1, sm1) / sm1 - x_s / sm2)

    # evaporation from the top-most non-empty tank
    E1 = e_pot * on1
    E2 = e_pot * (1.0 - on1) * on2
    E3 = e_pot * (1.0 - on1) * (1.0 - on2) * on3
    E4 = e_pot * (1.0 - on1) * (1.0 - on2) * (1.0 - on3) * on4

    # drainage between tanks and side outlets
    F12 = A0 * max(s_1 - sm1, 0.0)
    Y1 = A1 * max(s_1 - t1, 0.0)
    Y2 = A2 * max(s_1 - t2, 0.0)
    F23 = B0 * s_2
    Y3 = B1 * max(s_2 - t3, 0.0)
    F34 = C0 * s_3
    Y4 = C1 * max(s_3 - t4, 0.0)
    Y5 = D1 * s_4

    return {
        "rain_in": P,
        "t_1": T1, "t_2": T2,
        "e_1": E1, "e_2": E2, "e_3": E3, "e_4": E4,
        "f_12": F12, "f_23": F23, "f_34": F34,
        "y_1": Y1, "y_2": Y2, "y_3": Y3, "y_4": Y4, "y_5": Y5,
        "q_out": (Y1 + Y2 + Y3 + Y4 + Y5) * c_2,   # hillslope outflow [m^3/s]
    }


@register_model(
    "TankSMA", dim=5,
    state_names=("s_1", "x_s", "s_2", "s_3", "s_4"),
    description="Tank Model - SMA (MARRMoT 38): top tank S1 with secondary "
                "soil moisture Xs, then intermediate S2, sub-base S3 and base "
                "S4 tanks, each with side outlets. Rates in 1/d (k1, k2 in "
                "mm/d). Streamflow is the 'q_out' flux [m^3/s].",
    fluxes=fluxes_tank_sma,
    precalc=precalculations_basic,
    param_names=(("sm1", "m"), ("sm2", "m"), ("k1", "mm/d"), ("k2", "mm/d"),
                 ("A0", "1/d"), ("A1", "1/d"), ("A2", "1/d"), ("t1", "m"),
                 ("t2", "m"), ("B0", "1/d"), ("B1", "1/d"), ("t3", "m"),
                 ("C0", "1/d"), ("C1", "1/d"), ("t4", "m"), ("D1", "1/d")),
    default_params=GLOBAL_PARAMS_TANK_SMA,
    y0=(0.01, 0.03, 0.01, 0.02, 0.05),
    storages=("s_1", "x_s", "s_2", "s_3", "s_4"), streamflow="q_out",
    balance={
        "s_1": (("rain_in", "t_1"), ("t_2", "e_1", "f_12", "y_1", "y_2")),
        "x_s": (("t_2",),           ()),
        "s_2": (("f_12",),          ("e_2", "t_1", "f_23", "y_3")),
        "s_3": (("f_23",),          ("e_3", "f_34", "y_4")),
        "s_4": (("f_34",),          ("e_4", "y_5")),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "t_1":     (r"T_1",     r"\begin{cases} k_1\left(1 - \frac{S_1}{sm_1}\right)\omega(S_2) & S_1 < sm_1 \\ 0 & \text{otherwise} \end{cases}"),
        "t_2":     (r"T_2",     r"k_2\left(\frac{\min(S_1, sm_1)}{sm_1} - \frac{X_s}{sm_2}\right)"),
        "e_1":     (r"E_1",     r"E_{pot}\,\omega(S_1)"),
        "e_2":     (r"E_2",     r"E_{pot}\,[1 - \omega(S_1)]\,\omega(S_2)"),
        "e_3":     (r"E_3",     r"E_{pot}\,[1 - \omega(S_1)][1 - \omega(S_2)]\,\omega(S_3)"),
        "e_4":     (r"E_4",     r"E_{pot}\,[1 - \omega(S_1)][1 - \omega(S_2)][1 - \omega(S_3)]\,\omega(S_4)"),
        "f_12":    (r"F_{12}",  r"A_0\,\max(S_1 - sm_1,\,0)"),
        "y_1":     (r"Y_1",     r"A_1\,\max(S_1 - t_1,\,0)"),
        "y_2":     (r"Y_2",     r"A_2\,\max(S_1 - t_2,\,0)"),
        "f_23":    (r"F_{23}",  r"B_0\,S_2"),
        "y_3":     (r"Y_3",     r"B_1\,\max(S_2 - t_3,\,0)"),
        "f_34":    (r"F_{34}",  r"C_0\,S_3"),
        "y_4":     (r"Y_4",     r"C_1\,\max(S_3 - t_4,\,0)"),
        "y_5":     (r"Y_5",     r"D_1\,S_4"),
        "q_out":   (r"Q_{out}", r"c_2\,(Y_1 + Y_2 + Y_3 + Y_4 + Y_5)"),
    },
    extra_eqs=(
        (r"\omega(S)", r"\min\left(\frac{S}{\varepsilon},\ 1\right),\quad \varepsilon = 10^{-4}\ \text{m}\quad \text{(0 for an empty tank)}"),
        (r"k_1, k_2;\ A, B, C, D", r"\text{given in mm/d and 1/d, used in m/min and 1/min}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
)
def model_tank_sma(t, y, params, global_params, forcing,
                   parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_tank_sma(t, y, params, global_params, forcing)
    ans = np.zeros(5)
    ans[0] = (f["rain_in"] + f["t_1"] - f["t_2"] - f["e_1"] - f["f_12"]
              - f["y_1"] - f["y_2"])                                     # s_1
    ans[1] = f["t_2"]                                                    # x_s
    ans[2] = f["f_12"] - f["e_2"] - f["t_1"] - f["f_23"] - f["y_3"]      # s_2
    ans[3] = f["f_23"] - f["e_3"] - f["f_34"] - f["y_4"]                 # s_3
    ans[4] = f["f_34"] - f["e_4"] - f["y_5"]                             # s_4
    return ans


# ----------------------------------------------------------------------------
# SMAR (MARRMoT m_40_smar_8p_6s) + hillslope routing store Sr
# ----------------------------------------------------------------------------
# Port of step_model_40 in HydrologicModelingCourse/marrmot_models.py, written
# for a continuous ODE solver:
#   * MARRMoT routes R1 + R2 + (1-G)*R3 through a gamma unit hydrograph (N, K
#     in days), i.e. catchment routing. Here that runoff fills a hillslope
#     routing store Sr drained as q_rL = K_r * Sr^a_1, as Xinanjiang does with
#     its ponded store, so N and K are dropped;
#   * P* = max(P - Ep, 0) evaporates part of the rain before it reaches the
#     soil; that part is exposed as the flux e_0 so the water balance closes;
#   * layer overflow (S_i full -> S_{i+1}) uses MARRMoT's logistic smoother
#     (_smooth_excess); the evaporation cascade (E_i only once S_{i-1} is
#     empty) uses the TankSMA ramp _tank_on, which is 0 for an empty layer.
# As in the source, E1 draws on E* = max(Ep - P, 0) and E2..E5 on Ep.
def fluxes_smar(t, y, params, global_params, forcing):
    H, Y, Smax, C, G, KG, v_h, a_1 = global_params[0:8]
    Y = Y * 1e-3 * PER_DAY                  # mm/d -> m/min
    KG = KG * PER_DAY                       # 1/d  -> 1/min
    S_n = Smax / 5.0                        # capacity of each soil layer [m]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    on = [_tank_on(v) for v in y[0:5]]
    s = [max(v, 0.0) for v in y[0:5]]
    s_g, s_r = max(y[5], 0.0), max(y[6], 0.0)

    P = rain_mm_hr * c_1
    K_r = L / A_h * v_h * 60.0

    # effective rainfall / evaporation demand
    P_star = max(P - e_pot, 0.0)
    E_star = max(e_pot - P, 0.0)

    # surface partition: saturation excess, infiltration, infiltration excess
    R1 = P_star * H * min(sum(s) / Smax, 1.0)
    I = min(P_star - R1, Y)
    R2 = P_star - R1 - I

    # layers fill top-down: each passes its inflow on once it is full
    q12 = I * _smooth_excess(s[0], S_n)
    q23 = q12 * _smooth_excess(s[1], S_n)
    q34 = q23 * _smooth_excess(s[2], S_n)
    q45 = q34 * _smooth_excess(s[3], S_n)
    R3 = q45 * _smooth_excess(s[4], S_n)

    # evaporation: layer i only once layer i-1 is empty, reduced by C^(i-1)
    E1 = E_star * on[0]
    E2, E3, E4, E5 = (C ** i * e_pot * (1.0 - on[i - 1]) * on[i]
                      for i in range(1, 5))

    q_gL = KG * s_g
    q_rL = K_r * s_r ** a_1

    return {
        "rain_in": P,
        "e_0": P - P_star,                  # rain evaporated directly
        "p_star": P_star, "e_star": E_star,
        "r_1": R1, "inf": I, "r_2": R2,
        "q_12": q12, "q_23": q23, "q_34": q34, "q_45": q45, "r_3": R3,
        "e_1": E1, "e_2": E2, "e_3": E3, "e_4": E4, "e_5": E5,
        "r_g": G * R3, "r_3r": (1.0 - G) * R3,
        "q_gL": q_gL, "q_rL": q_rL,
        "q_out": (q_rL + q_gL) * c_2,       # hillslope outflow [m^3/s]
    }


@register_model(
    "SMAR", dim=7,
    state_names=("s_1", "s_2", "s_3", "s_4", "s_5", "s_g", "s_r"),
    description="SMAR (MARRMoT 40): five soil layers (s_1..s_5) that fill "
                "top-down and evaporate at C^(i-1)*Ep, plus groundwater (s_g). "
                "Direct runoff R1 + R2 + (1-G)*R3 fills a routing store s_r "
                "(replaces the gamma UH), drained as K_r*Sr^a_1. Y in mm/d, "
                "KG in 1/d. Streamflow is the 'q_out' flux [m^3/s].",
    fluxes=fluxes_smar,
    precalc=precalculations_basic,
    param_names=(("H", "-"), ("Y", "mm/d"), ("Smax", "m"), ("C", "-"),
                 ("G", "-"), ("KG", "1/d"), ("v_h", "m/s"), ("a_1", "-")),
    default_params=GLOBAL_PARAMS_SMAR,
    y0=(0.03, 0.03, 0.015, 0.0, 0.0, 0.005, 0.0),
    storages=("s_1", "s_2", "s_3", "s_4", "s_5", "s_g", "s_r"),
    streamflow="q_out",
    balance={
        "s_1": (("inf",),                 ("e_1", "q_12")),
        "s_2": (("q_12",),                ("e_2", "q_23")),
        "s_3": (("q_23",),                ("e_3", "q_34")),
        "s_4": (("q_34",),                ("e_4", "q_45")),
        "s_5": (("q_45",),                ("e_5", "r_3")),
        "s_g": (("r_g",),                 ("q_gL",)),
        "s_r": (("r_1", "r_2", "r_3r"),   ("q_rL",)),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "e_0":     (r"E_0",     r"\min(P,\ E_{pot})"),
        "p_star":  (r"P^*",     r"\max(P - E_{pot},\ 0)"),
        "e_star":  (r"E^*",     r"\max(E_{pot} - P,\ 0)"),
        "r_1":     (r"R_1",     r"H\,P^*\,\min\left(\frac{\sum_i S_i}{S_{max}},\ 1\right)"),
        "inf":     (r"I",       r"\min(P^* - R_1,\ Y)"),
        "r_2":     (r"R_2",     r"P^* - R_1 - I"),
        "q_12":    (r"q_{12}",  r"I\,\sigma(S_1, S_n)"),
        "q_23":    (r"q_{23}",  r"q_{12}\,\sigma(S_2, S_n)"),
        "q_34":    (r"q_{34}",  r"q_{23}\,\sigma(S_3, S_n)"),
        "q_45":    (r"q_{45}",  r"q_{34}\,\sigma(S_4, S_n)"),
        "r_3":     (r"R_3",     r"q_{45}\,\sigma(S_5, S_n)"),
        "e_1":     (r"E_1",     r"E^*\,\omega(S_1)"),
        "e_2":     (r"E_2",     r"C\,E_{pot}\,[1 - \omega(S_1)]\,\omega(S_2)"),
        "e_3":     (r"E_3",     r"C^2\,E_{pot}\,[1 - \omega(S_2)]\,\omega(S_3)"),
        "e_4":     (r"E_4",     r"C^3\,E_{pot}\,[1 - \omega(S_3)]\,\omega(S_4)"),
        "e_5":     (r"E_5",     r"C^4\,E_{pot}\,[1 - \omega(S_4)]\,\omega(S_5)"),
        "r_g":     (r"R_g",     r"G\,R_3"),
        "r_3r":    (r"R_{3r}",  r"(1 - G)\,R_3"),
        "q_gL":    (r"q_{gL}",  r"K_G\,S_g"),
        "q_rL":    (r"q_{rL}",  r"K_r\,S_r^{a_1}"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{rL} + q_{gL})"),
    },
    extra_eqs=(
        (r"S_n", r"S_{max} / 5\quad \text{(capacity of each layer)}"),
        SMOOTH_EXCESS_EQ,
        (r"\omega(S)", r"\min\left(\frac{S}{\varepsilon},\ 1\right),\quad \varepsilon = 10^{-4}\ \text{m}\quad \text{(0 for an empty layer)}"),
        (r"K_r", r"60\,v_h\,\frac{L}{A_h}\quad \text{(replaces MARRMoT's gamma UH)}"),
        (r"Y,\ K_G", r"\text{given in mm/d and 1/d, used in m/min and 1/min}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # R3 leaves S5 but is split: R_g -> Sg and R_3r -> Sr. E_0 is rain that
    # evaporates before reaching any storage.
    diagram={"r_3": None, "r_g": ("s_5", "s_g"), "r_3r": ("s_5", "s_r"),
             "e_0": (RAIN, ET)},
)
def model_smar(t, y, params, global_params, forcing,
               parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_smar(t, y, params, global_params, forcing)
    ans = np.zeros(7)
    ans[0] = f["inf"] - f["e_1"] - f["q_12"]                     # s_1
    ans[1] = f["q_12"] - f["e_2"] - f["q_23"]                    # s_2
    ans[2] = f["q_23"] - f["e_3"] - f["q_34"]                    # s_3
    ans[3] = f["q_34"] - f["e_4"] - f["q_45"]                    # s_4
    ans[4] = f["q_45"] - f["e_5"] - f["r_3"]                     # s_5
    ans[5] = f["r_g"] - f["q_gL"]                                # s_g
    ans[6] = f["r_1"] + f["r_2"] + f["r_3r"] - f["q_rL"]         # s_r
    return ans


# ----------------------------------------------------------------------------
# Hillslope (MARRMoT m_13_hillslope_7p_2s) + hillslope routing store Sr
# ----------------------------------------------------------------------------
# Port of step_model_13 in marrmot_models.py, written for a continuous ODE
# solver:
#   * MARRMoT lags the surface part of the saturation excess, Q_se,s = a*Q_se,
#     through a unit hydrograph of time base T_h. Here it fills a hillslope
#     routing store Sr drained as q_rL = K_r * Sr^a_1, as SMAR does, so T_h is
#     dropped;
#   * interception P - P_e = min(P, D_w) evaporates before reaching the soil;
#     it is exposed as the flux e_i so the water balance closes;
#   * evaporation and capillary rise use the TankSMA ramp _tank_on (0 for an
#     empty store, as MARRMoT's min(Ep, S/dt) and min(C, S/dt) limits).
#     Capillary rise also shuts off as Sw reaches S_h_max (_smooth_excess);
#     otherwise a constant C could fill Sw past its capacity.
def fluxes_hillslope(t, y, params, global_params, forcing):
    D_w, S_h_max, beta_h, a, C, K_h, v_h, a_1 = global_params[0:8]
    D_w = D_w * 1e-3 * PER_DAY              # mm/d -> m/min
    C = C * 1e-3 * PER_DAY                  # mm/d -> m/min
    K_h = K_h * PER_DAY                     # 1/d  -> 1/min

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    on_w, on_g = _tank_on(y[0]), _tank_on(y[1])
    s_w, s_g, s_r = (max(v, 0.0) for v in y[0:3])

    P = rain_mm_hr * c_1
    K_r = L / A_h * v_h * 60.0

    # interception, then saturation excess from a variable contributing area
    P_e = max(P - D_w, 0.0)
    Q_se = (1.0 - (1.0 - min(s_w / S_h_max, 1.0)) ** beta_h) * P_e

    E_w = e_pot * on_w
    cap = C * on_g * (1.0 - _smooth_excess(s_w, S_h_max))

    q_gL = K_h * s_g
    q_rL = K_r * s_r ** a_1

    return {
        "rain_in": P,
        "e_i": P - P_e,                     # intercepted rain, evaporated
        "p_e": P_e, "e_w": E_w, "q_se": Q_se,
        "q_sr": a * Q_se, "q_sg": (1.0 - a) * Q_se,
        "cap": cap,
        "q_gL": q_gL, "q_rL": q_rL,
        "q_out": (q_rL + q_gL) * c_2,       # hillslope outflow [m^3/s]
    }


@register_model(
    "Hillslope", dim=3,
    state_names=("s_w", "s_g", "s_r"),
    description="Hillslope (MARRMoT 13): soil water (s_w) with constant "
                "interception loss D_w and saturation excess from a variable "
                "contributing area, plus groundwater (s_g) with capillary "
                "rise. The surface part a*Q_se fills a routing store s_r "
                "(replaces the UH), drained as K_r*Sr^a_1. D_w, C in mm/d, "
                "K_h in 1/d. Streamflow is the 'q_out' flux [m^3/s].",
    fluxes=fluxes_hillslope,
    precalc=precalculations_basic,
    param_names=(("D_w", "mm/d"), ("S_h_max", "m"), ("beta_h", "-"),
                 ("a", "-"), ("C", "mm/d"), ("K_h", "1/d"),
                 ("v_h", "m/s"), ("a_1", "-")),
    default_params=GLOBAL_PARAMS_HILLSLOPE,
    y0=(0.05, 0.005, 0.0),
    storages=("s_w", "s_g", "s_r"), streamflow="q_out",
    balance={
        "s_w": (("p_e", "cap"), ("e_w", "q_se")),
        "s_g": (("q_sg",),      ("cap", "q_gL")),
        "s_r": (("q_sr",),      ("q_rL",)),
    },
    flux_eqs={
        "rain_in": (r"P",        r"c_1\,p(t)"),
        "e_i":     (r"E_i",      r"\min(P,\ D_w)"),
        "p_e":     (r"P_e",      r"\max(P - D_w,\ 0)"),
        "e_w":     (r"E_w",      r"E_{pot}\,\omega(S_w)"),
        "q_se":    (r"Q_{se}",   r"\left[1 - \left(1 - \frac{S_w}{S_{h,max}}\right)^{\beta_h}\right] P_e"),
        "q_sr":    (r"Q_{se,s}", r"a\,Q_{se}"),
        "q_sg":    (r"Q_{se,g}", r"(1 - a)\,Q_{se}"),
        "cap":     (r"C_r",      r"C\,\omega(S_g)\,[1 - \sigma(S_w, S_{h,max})]"),
        "q_gL":    (r"Q_{h,gw}", r"K_h\,S_g"),
        "q_rL":    (r"Q_{h,srf}", r"K_r\,S_r^{a_1}"),
        "q_out":   (r"Q_{out}",  r"c_2\,(Q_{h,srf} + Q_{h,gw})"),
    },
    extra_eqs=(
        SMOOTH_EXCESS_EQ,
        (r"\omega(S)", r"\min\left(\frac{S}{\varepsilon},\ 1\right),\quad \varepsilon = 10^{-4}\ \text{m}\quad \text{(0 for an empty store)}"),
        (r"K_r", r"60\,v_h\,\frac{L}{A_h}\quad \text{(replaces MARRMoT's UH of time base } T_h\text{)}"),
        (r"D_w,\ C,\ K_h", r"\text{given in mm/d and 1/d, used in m/min and 1/min}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # Q_se leaves Sw but is split: Q_se,s -> Sr and Q_se,g -> Sg. E_i is rain
    # intercepted and evaporated before reaching any storage.
    diagram={"q_se": None, "q_sr": ("s_w", "s_r"), "q_sg": ("s_w", "s_g"),
             "e_i": (RAIN, ET)},
)
def model_hillslope(t, y, params, global_params, forcing,
                    parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_hillslope(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = f["p_e"] + f["cap"] - f["e_w"] - f["q_se"]          # s_w
    ans[1] = f["q_sg"] - f["cap"] - f["q_gL"]                    # s_g
    ans[2] = f["q_sr"] - f["q_rL"]                               # s_r
    return ans


# ----------------------------------------------------------------------------
# Susannah Brook 1 (MARRMoT m_09_susannah1_6p_2s) + ponded store Sp
# ----------------------------------------------------------------------------
# Port of step_model_09 in marrmot_models.py, written for a continuous ODE
# solver:
#   * MARRMoT sends the saturation excess Q_se straight to the stream. Here
#     it fills a ponded store Sp drained as q_pL = K_p * Sp^a_p, as CRB3 and
#     NewZealandV1 do;
#   * Q_ss = ((Su - S_fc)/a)^(1/b) and Q_b = (Sg/a)^(1/b) are not
#     dimensionally homogeneous, so they are evaluated in MARRMoT's units
#     (mm, d -> mm/d) and converted to m/min (_marrmot_power);
#   * saturation excess uses MARRMoT's logistic smoother (_smooth_excess).
def _marrmot_power(S, a, b):
    """MARRMoT's (S/a)^(1/b) with S in mm and a in d, for S given in [m];
    returns [m/min]. Zero for S <= 0."""
    return (max(S, 0.0) * 1e3 / a) ** (1.0 / b) * 1e-3 * PER_DAY


def fluxes_susannah1(t, y, params, global_params, forcing):
    S_b, S_fc, M, a, b, r, v_h, a_p = global_params[0:8]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_uz, s_gw, s_p = (max(v, 0.0) for v in y[0:3])

    P = rain_mm_hr * c_1
    K_p = L / A_h * v_h * 60.0

    # evaporation: bare soil and vegetation
    e_bs = s_uz / S_b * (1.0 - M) * e_pot
    e_veg = M * e_pot if s_uz > S_fc else s_uz / S_fc * M * e_pot

    # saturation excess -> ponded storage
    q_se = P * _smooth_excess(s_uz, S_b)

    # subsurface flow above field capacity, split to groundwater / channel
    q_ss = _marrmot_power(s_uz - S_fc, a, b)
    q_bL = _marrmot_power(s_gw, a, b)
    q_pL = K_p * s_p ** a_p

    return {
        "rain_in": P,
        "e_bs": e_bs, "e_veg": e_veg,
        "q_se": q_se, "q_ss": q_ss,
        "q_r": r * q_ss, "q_sL": (1.0 - r) * q_ss,
        "q_bL": q_bL, "q_pL": q_pL,
        "q_out": (q_pL + (1.0 - r) * q_ss + q_bL) * c_2,   # [m^3/s]
    }


@register_model(
    "Susannah1", dim=3,
    state_names=("s_uz", "s_gw", "s_p"),
    description="Susannah Brook 1 (MARRMoT 9): upper soil zone (s_uz) with "
                "bare-soil and vegetation evaporation, saturation excess and "
                "non-linear subsurface flow Q_ss, a fraction r of which "
                "recharges groundwater (s_gw). Saturation excess Q_se fills a "
                "ponded store s_p drained as K_p*Sp^a_p. a in d. Streamflow "
                "is the 'q_out' flux [m^3/s].",
    fluxes=fluxes_susannah1,
    precalc=precalculations_basic,
    param_names=(("S_b", "m"), ("S_fc", "m"), ("M", "-"), ("a", "d"),
                 ("b", "-"), ("r", "-"), ("v_h", "m/s"), ("a_p", "-")),
    default_params=GLOBAL_PARAMS_SUSANNAH1,
    y0=(0.12, 0.01, 0.0),
    storages=("s_uz", "s_gw", "s_p"), streamflow="q_out",
    balance={
        "s_uz": (("rain_in",), ("e_bs", "e_veg", "q_se", "q_ss")),
        "s_gw": (("q_r",),     ("q_bL",)),
        "s_p":  (("q_se",),    ("q_pL",)),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "e_bs":    (r"E_{bs}",  r"\frac{S_{uz}}{S_b}\,(1 - M)\,E_{pot}"),
        "e_veg":   (r"E_{veg}", r"\begin{cases} M\,E_{pot} & S_{uz} > S_{fc} \\ \frac{S_{uz}}{S_{fc}}\,M\,E_{pot} & \text{otherwise} \end{cases}"),
        "q_se":    (r"Q_{se}",  r"P\,\sigma(S_{uz}, S_b)"),
        "q_ss":    (r"Q_{ss}",  r"\left(\frac{\max(S_{uz} - S_{fc},\ 0)}{a}\right)^{1/b}"),
        "q_r":     (r"Q_r",     r"r\,Q_{ss}"),
        "q_sL":    (r"q_{sL}",  r"(1 - r)\,Q_{ss}"),
        "q_bL":    (r"Q_b",     r"\left(\frac{S_{gw}}{a}\right)^{1/b}"),
        "q_pL":    (r"q_{pL}",  r"K_p\,S_p^{a_p}"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pL} + q_{sL} + Q_b)"),
    },
    extra_eqs=(
        SMOOTH_EXCESS_EQ,
        (r"K_p", r"60\,v_h\,\frac{L}{A_h}\quad \text{(ponded store; MARRMoT sends } Q_{se} \text{ straight to the stream)}"),
        (r"Q_{ss},\ Q_b", r"\text{evaluated with } S \text{ in mm and } a \text{ in d (mm/d), used in m/min}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # Q_ss leaves Su but is split: Q_r -> Sgw and q_sL -> channel.
    diagram={"q_ss": None, "q_r": ("s_uz", "s_gw"), "q_sL": ("s_uz", CHANNEL)},
)
def model_susannah1(t, y, params, global_params, forcing,
                    parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_susannah1(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = (f["rain_in"] - f["e_bs"] - f["e_veg"] - f["q_se"]
              - f["q_ss"])                                       # s_uz
    ans[1] = f["q_r"] - f["q_bL"]                                # s_gw
    ans[2] = f["q_se"] - f["q_pL"]                               # s_p
    return ans


# ----------------------------------------------------------------------------
# Susannah Brook 2 (MARRMoT m_10_susannah2_6p_2s) + ponded store Sp
# ----------------------------------------------------------------------------
# Port of step_model_10 in marrmot_models.py, written for a continuous ODE
# solver:
#   * MARRMoT sends the saturation excess Q_SE straight to the stream. Here
#     it fills a ponded store Sp drained as q_pL = K_p * Sp^a_p;
#   * the unsaturated zone shrinks as the saturated zone rises: its field
#     capacity is S_usfc = (S_b - S_sat) * fc / phi. Water above it, S_e,
#     drains to S_sat. MARRMoT removes it in one time step (excess / dt);
#     here it drains with time scale SUSANNAH_EXCESS_TAU;
#   * S_e enters S_sat (as in MARRMoT; step_model_10 dropped it from dS_sat,
#     which lost water);
#   * the deep recharge Q_R leaves the hillslope (node LOSS in the diagram);
#   * c*S_sat^d is evaluated in MARRMoT's units (mm -> mm/d), then
#     converted to m/min;
#   * thresholds use MARRMoT's logistic smoother (_smooth_excess).
SUSANNAH_EXCESS_TAU = 60.0          # drainage time scale of S_e [min]


def fluxes_susannah2(t, y, params, global_params, forcing):
    S_b, phi, fc, r, c, d, v_h, a_p = global_params[0:8]

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_us, s_sat, s_p = (max(v, 0.0) for v in y[0:3])

    P = rain_mm_hr * c_1
    K_p = L / A_h * v_h * 60.0

    # field capacity of the (variable-size) unsaturated zone
    S_usfc = max(max(S_b - s_sat, 0.0) * fc / phi, 1e-6)

    e_us = s_us / S_b * e_pot
    e_sat = s_sat / S_b * e_pot

    # rain passes to the saturated zone once Sus is at field capacity
    r_g = P * _smooth_excess(s_us, S_usfc)
    s_e = max(s_us - S_usfc, 0.0) / SUSANNAH_EXCESS_TAU

    # saturation excess -> ponded storage
    q_se = (r_g + s_e) * _smooth_excess(s_sat, S_b)

    drain = c * (s_sat * 1e3) ** d * 1e-3 * PER_DAY      # mm/d -> m/min
    q_pL = K_p * s_p ** a_p

    return {
        "rain_in": P,
        "e_us": e_us, "e_sat": e_sat,
        "r_g": r_g, "s_e": s_e, "q_se": q_se,
        "q_sL": (1.0 - r) * drain, "q_r": r * drain,
        "q_pL": q_pL,
        "q_out": (q_pL + (1.0 - r) * drain) * c_2,          # [m^3/s]
    }


@register_model(
    "Susannah2", dim=3,
    state_names=("s_us", "s_sat", "s_p"),
    description="Susannah Brook 2 (MARRMoT 10): unsaturated (s_us) and "
                "saturated (s_sat) zones; the unsaturated zone's field "
                "capacity shrinks as s_sat rises. Non-linear subsurface flow "
                "c*Ssat^d is split between the stream and deep groundwater "
                "(lost). Saturation excess Q_SE fills a ponded store s_p "
                "drained as K_p*Sp^a_p. c in 1/d. Streamflow is the 'q_out' "
                "flux [m^3/s].",
    fluxes=fluxes_susannah2,
    precalc=precalculations_basic,
    param_names=(("S_b", "m"), ("phi", "-"), ("fc", "-"), ("r", "-"),
                 ("c", "1/d"), ("d", "-"), ("v_h", "m/s"), ("a_p", "-")),
    default_params=GLOBAL_PARAMS_SUSANNAH2,
    y0=(0.025, 0.24, 0.0),
    storages=("s_us", "s_sat", "s_p"), streamflow="q_out",
    balance={
        "s_us":  (("rain_in",),     ("e_us", "r_g", "s_e")),
        "s_sat": (("r_g", "s_e"),   ("e_sat", "q_se", "q_sL", "q_r")),
        "s_p":   (("q_se",),        ("q_pL",)),
    },
    flux_eqs={
        "rain_in": (r"P",        r"c_1\,p(t)"),
        "e_us":    (r"E_{us}",   r"\frac{S_{us}}{S_b}\,E_{pot}"),
        "r_g":     (r"r_g",      r"P\,\sigma(S_{us}, S_{us,fc})"),
        "s_e":     (r"S_e",      r"\frac{\max(S_{us} - S_{us,fc},\ 0)}{\tau_e}"),
        "e_sat":   (r"E_{sat}",  r"\frac{S_{sat}}{S_b}\,E_{pot}"),
        "q_se":    (r"Q_{SE}",   r"(r_g + S_e)\,\sigma(S_{sat}, S_b)"),
        "q_sL":    (r"Q_{SS}",   r"(1 - r)\,c\,S_{sat}^{d}"),
        "q_r":     (r"Q_R",      r"r\,c\,S_{sat}^{d}"),
        "q_pL":    (r"q_{pL}",   r"K_p\,S_p^{a_p}"),
        "q_out":   (r"Q_{out}",  r"c_2\,(q_{pL} + Q_{SS})"),
    },
    extra_eqs=(
        (r"S_{us,fc}", r"(S_b - S_{sat})\,\frac{f_c}{\phi}"),
        (r"\tau_e", rf"{SUSANNAH_EXCESS_TAU:g}\ \text{{min}}\quad \text{{(MARRMoT: one time step)}}"),
        SMOOTH_EXCESS_EQ,
        (r"K_p", r"60\,v_h\,\frac{L}{A_h}\quad \text{(ponded store; MARRMoT sends } Q_{SE} \text{ straight to the stream)}"),
        (r"c\,S_{sat}^{d}", r"\text{evaluated with } S_{sat} \text{ in mm and } c \text{ in 1/d (mm/d), used in m/min}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # Q_R is deep groundwater recharge, lost from the hillslope.
    diagram={"q_r": ("s_sat", LOSS)},
)
def model_susannah2(t, y, params, global_params, forcing,
                    parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_susannah2(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = f["rain_in"] - f["e_us"] - f["r_g"] - f["s_e"]      # s_us
    ans[1] = (f["r_g"] + f["s_e"] - f["e_sat"] - f["q_se"]
              - f["q_sL"] - f["q_r"])                            # s_sat
    ans[2] = f["q_se"] - f["q_pL"]                               # s_p
    return ans


# ----------------------------------------------------------------------------
# TOPMODEL (MARRMoT m_14_topmodel_7p_2s) + ponded store Sp
# ----------------------------------------------------------------------------
# Port of step_model_14 in marrmot_models.py, written for a continuous ODE
# solver:
#   * MARRMoT sends the saturated-area overland flow Q_of and the saturation
#     excess Q_ex straight to the stream. Here both fill a ponded store Sp
#     drained as q_pL = K_p * Sp^a_p;
#   * S_SZ is a storage DEFICIT: leakage Q_v lowers it and baseflow Q_b
#     raises it. It is not clipped at 0: a negative deficit makes Q_b grow
#     exponentially, which pulls it back;
#   * the saturated fraction A_c is the share of the (shifted, mu = 3) gamma
#     distribution of the topographic index above zeta_crit = f*S_SZ + lambda;
#   * Q_v = K_d*(Suz - S_t*Smax)/(Smax*(1 - S_t)) only balances in units if
#     K_d is a rate, so K_d is the leakage at a full store [mm/d];
#   * saturation excess uses MARRMoT's logistic smoother (_smooth_excess).
TOPMODEL_MU = 3.0                   # shift of the topographic-index gamma


def fluxes_topmodel(t, y, params, global_params, forcing):
    S_max, S_t, K_d, q_0, f, chi, phi, v_h, a_p = global_params[0:9]
    K_d = K_d * 1e-3 * PER_DAY              # mm/d -> m/min
    q_0 = q_0 * 1e-3 * PER_DAY              # mm/d -> m/min
    f = f * 1e3                             # 1/mm -> 1/m

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    s_uz, s_p = max(y[0], 0.0), max(y[2], 0.0)
    s_sz = y[1]                             # deficit, may be < 0

    P = rain_mm_hr * c_1
    K_p = L / A_h * v_h * 60.0
    S_d = S_t * S_max                       # drainage threshold [m]

    # saturated fraction: topographic index above zeta_crit
    x = max((f * s_sz + chi * phi) / chi, 0.0)       # (zeta_crit - mu) / chi
    A_c = float(gammaincc(phi, x))

    q_of = A_c * P                          # rain on the saturated area
    p_eff = P - q_of
    q_ex = p_eff * _smooth_excess(s_uz, S_max)

    e_a = e_pot if s_uz > S_d else s_uz / S_d * e_pot
    q_v = K_d * (s_uz - S_d) / (S_max - S_d) if s_uz > S_d else 0.0
    q_b = q_0 * np.exp(min(-f * s_sz, 50.0))
    q_pL = K_p * s_p ** a_p

    return {
        "rain_in": P,
        "a_c": A_c,
        "q_of": q_of, "p_eff": p_eff, "q_ex": q_ex,
        "e_a": e_a, "q_v": q_v, "q_b": q_b, "q_pL": q_pL,
        "q_out": (q_pL + q_b) * c_2,                    # [m^3/s]
    }


@register_model(
    "TOPMODEL", dim=3,
    state_names=("s_uz", "s_sz", "s_p"),
    description="TOPMODEL (MARRMoT 14): unsaturated zone (s_uz) leaking to a "
                "saturated zone tracked as a storage DEFICIT (s_sz, larger = "
                "drier). The saturated fraction A_c comes from a gamma "
                "distribution of the topographic index; rain on it (Q_of) and "
                "saturation excess (Q_ex) fill a ponded store s_p drained as "
                "K_p*Sp^a_p. Baseflow q_0*exp(-f*Ssz). K_d, q_0 in mm/d, f in "
                "1/mm. Streamflow is the 'q_out' flux [m^3/s].",
    fluxes=fluxes_topmodel,
    precalc=precalculations_basic,
    param_names=(("S_UZmax", "m"), ("S_t", "-"), ("K_d", "mm/d"),
                 ("q_0", "mm/d"), ("f", "1/mm"), ("chi", "-"), ("phi", "-"),
                 ("v_h", "m/s"), ("a_p", "-")),
    default_params=GLOBAL_PARAMS_TOPMODEL,
    y0=(0.06, 0.04, 0.0),
    storages=("s_uz", "s_sz", "s_p"), streamflow="q_out",
    # s_sz is a deficit: Q_b raises it, Q_v lowers it.
    balance={
        "s_uz": (("p_eff",),       ("e_a", "q_ex", "q_v")),
        "s_sz": (("q_b",),         ("q_v",)),
        "s_p":  (("q_of", "q_ex"), ("q_pL",)),
    },
    flux_eqs={
        "rain_in": (r"P",       r"c_1\,p(t)"),
        "a_c":     (r"A_c",     r"\frac{\Gamma(\phi,\ x)}{\Gamma(\phi)},\quad x = \frac{\zeta_{crit} - \mu}{\chi}"),
        "q_of":    (r"Q_{of}",  r"A_c\,P"),
        "p_eff":   (r"P_{eff}", r"P - Q_{of}"),
        "q_ex":    (r"Q_{ex}",  r"P_{eff}\,\sigma(S_{uz}, S_{uz,max})"),
        "e_a":     (r"E_a",     r"\begin{cases} E_{pot} & S_{uz} > S_t\,S_{uz,max} \\ \frac{S_{uz}}{S_t\,S_{uz,max}}\,E_{pot} & \text{otherwise} \end{cases}"),
        "q_v":     (r"Q_v",     r"\begin{cases} K_d\,\frac{S_{uz} - S_t\,S_{uz,max}}{S_{uz,max}\,(1 - S_t)} & S_{uz} > S_t\,S_{uz,max} \\ 0 & \text{otherwise} \end{cases}"),
        "q_b":     (r"Q_b",     r"q_0\,e^{-f\,S_{sz}}"),
        "q_pL":    (r"q_{pL}",  r"K_p\,S_p^{a_p}"),
        "q_out":   (r"Q_{out}", r"c_2\,(q_{pL} + Q_b)"),
    },
    extra_eqs=(
        (r"S_{sz}", r"\text{saturated-zone storage deficit (larger = drier)}"),
        (r"\zeta_{crit}", rf"f\,S_{{sz}} + \lambda,\quad \lambda = \chi\,\phi + \mu,\quad \mu = {TOPMODEL_MU:g}"),
        SMOOTH_EXCESS_EQ,
        (r"K_p", r"60\,v_h\,\frac{L}{A_h}\quad \text{(ponded store; MARRMoT sends } Q_{of},\ Q_{ex} \text{ straight to the stream)}"),
        (r"K_d,\ q_0,\ f", r"\text{given in mm/d, mm/d and 1/mm, used in m/min and 1/m}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # Water moves Suz -> Ssz -> channel; the deficit balance above runs the
    # other way, so both arrows are placed by hand. A_c is a fraction.
    diagram={"q_v": ("s_uz", "s_sz"), "q_b": ("s_sz", CHANNEL),
             "q_of": (RAIN, "s_p"), "p_eff": (RAIN, "s_uz")},
)
def model_topmodel(t, y, params, global_params, forcing,
                   parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_topmodel(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = f["p_eff"] - f["e_a"] - f["q_ex"] - f["q_v"]        # s_uz
    ans[1] = f["q_b"] - f["q_v"]                                 # s_sz (deficit)
    ans[2] = f["q_of"] + f["q_ex"] - f["q_pL"]                   # s_p
    return ans


# ----------------------------------------------------------------------------
# Plateau (MARRMoT m_15_plateau_8p_2s) + ponded store Sp
# ----------------------------------------------------------------------------
# Port of step_model_15 in marrmot_models.py, written for a continuous ODE
# solver:
#   * MARRMoT lags the infiltration excess P_ie through a unit hydrograph of
#     time base T_p (giving Q_p,ieo). Here P_ie fills a ponded store Sp
#     drained as q_pL = K_pl * Sp^a_p, so T_p is dropped. K_pl is not
#     MARRMoT's K_p, which stays the groundwater runoff coefficient;
#   * interception P - P_e = min(P, D_p) evaporates before reaching the soil;
#     it is exposed as the flux e_i so the water balance closes;
#   * capillary rise uses the TankSMA ramp _tank_on (0 for an empty
#     groundwater store, as MARRMoT's min(C, S/dt) limit);
#   * once Su is full, infiltration and capillary rise pass on as recharge R
#     (MARRMoT's logistic smoother, _smooth_excess).
def fluxes_plateau(t, y, params, global_params, forcing):
    F_max, D_p, S_max, lp, p, C, K_p, v_h, a_p = global_params[0:9]
    F_max = F_max * 1e-3 * PER_DAY          # mm/d -> m/min
    D_p = D_p * 1e-3 * PER_DAY              # mm/d -> m/min
    C = C * 1e-3 * PER_DAY                  # mm/d -> m/min
    K_p = K_p * PER_DAY                     # 1/d  -> 1/min

    rain_mm_hr, e_pot = _read_forcing(forcing, t)
    L, A_h, invtau, k_2, k_i, c_1, c_2 = params
    on_gw = _tank_on(y[1])
    s_u, s_gw, s_p = (max(v, 0.0) for v in y[0:3])

    P = rain_mm_hr * c_1
    K_pl = L / A_h * v_h * 60.0
    S_wp = lp * S_max                       # wilting point [m]

    # interception, then infiltration up to F_max
    P_e = max(P - D_p, 0.0)
    P_i = min(P_e, F_max)
    P_ie = P_e - P_i                        # infiltration excess -> Sp

    cap = C * on_gw
    e_t = e_pot * max(p * (s_u - S_wp) / (S_max - S_wp), 0.0)
    R = (P_i + cap) * _smooth_excess(s_u, S_max)

    q_gL = K_p * s_gw
    q_pL = K_pl * s_p ** a_p

    return {
        "rain_in": P,
        "e_i": P - P_e,                     # intercepted rain, evaporated
        "p_e": P_e, "p_i": P_i, "p_ie": P_ie,
        "cap": cap, "e_t": e_t, "r": R,
        "q_gL": q_gL, "q_pL": q_pL,
        "q_out": (q_pL + q_gL) * c_2,       # hillslope outflow [m^3/s]
    }


@register_model(
    "Plateau", dim=3,
    state_names=("s_u", "s_gw", "s_p"),
    description="Plateau (MARRMoT 15): constant interception loss D_p, "
                "infiltration up to F_max into soil water (s_u) with "
                "transpiration above a wilting point, recharge R once s_u is "
                "full, and groundwater (s_gw) with capillary rise C and "
                "linear runoff K_p. The infiltration excess fills a ponded "
                "store s_p (replaces the UH), drained as K_pl*Sp^a_p. F_max, "
                "D_p, C in mm/d, K_p in 1/d. Streamflow is the 'q_out' flux "
                "[m^3/s].",
    fluxes=fluxes_plateau,
    precalc=precalculations_basic,
    param_names=(("F_max", "mm/d"), ("D_p", "mm/d"), ("S_umax", "m"),
                 ("lp", "-"), ("p", "-"), ("C", "mm/d"), ("K_p", "1/d"),
                 ("v_h", "m/s"), ("a_p", "-")),
    default_params=GLOBAL_PARAMS_PLATEAU,
    y0=(0.12, 0.01, 0.0),
    storages=("s_u", "s_gw", "s_p"), streamflow="q_out",
    balance={
        "s_u":  (("p_i", "cap"), ("e_t", "r")),
        "s_gw": (("r",),         ("cap", "q_gL")),
        "s_p":  (("p_ie",),      ("q_pL",)),
    },
    flux_eqs={
        "rain_in": (r"P",         r"c_1\,p(t)"),
        "e_i":     (r"E_i",       r"\min(P,\ D_p)"),
        "p_e":     (r"P_e",       r"\max(P - D_p,\ 0)"),
        "p_i":     (r"P_i",       r"\min(P_e,\ F_{max})"),
        "p_ie":    (r"P_{ie}",    r"P_e - P_i"),
        "cap":     (r"C_r",       r"C\,\omega(S_{gw})"),
        "e_t":     (r"E_t",       r"E_{pot}\,\max\left(p\,\frac{S_u - S_{wp}}{S_{u,max} - S_{wp}},\ 0\right)"),
        "r":       (r"R",         r"(P_i + C_r)\,\sigma(S_u, S_{u,max})"),
        "q_gL":    (r"Q_{p,gw}",  r"K_p\,S_{gw}"),
        "q_pL":    (r"q_{pL}",    r"K_{pl}\,S_p^{a_p}"),
        "q_out":   (r"Q_{out}",   r"c_2\,(q_{pL} + Q_{p,gw})"),
    },
    extra_eqs=(
        (r"S_{wp}", r"l_p\,S_{u,max}\quad \text{(wilting point)}"),
        SMOOTH_EXCESS_EQ,
        (r"\omega(S)", r"\min\left(\frac{S}{\varepsilon},\ 1\right),\quad \varepsilon = 10^{-4}\ \text{m}\quad \text{(0 for an empty store)}"),
        (r"K_{pl}", r"60\,v_h\,\frac{L}{A_h}\quad \text{(ponded store; replaces MARRMoT's UH of time base } T_p \text{ on } P_{ie}\text{)}"),
        (r"F_{max},\ D_p,\ C,\ K_p", r"\text{given in mm/d and 1/d, used in m/min and 1/min}"),
        (r"c_1,\ c_2", r"\frac{10^{-3}}{60}\ \text{(mm/h} \to \text{m/min)},\quad \frac{A_h}{60}\ \text{(m/min} \to \text{m}^3\text{/s)}"),
    ),
    # E_i is rain intercepted and evaporated before reaching any storage.
    diagram={"e_i": (RAIN, ET)},
)
def model_plateau(t, y, params, global_params, forcing,
                  parents_q=0.0, parents_qb=0.0):
    # parents_q / parents_qb are ignored: routing is not part of this model.
    f = fluxes_plateau(t, y, params, global_params, forcing)
    ans = np.zeros(3)
    ans[0] = f["p_i"] + f["cap"] - f["e_t"] - f["r"]             # s_u
    ans[1] = f["r"] - f["cap"] - f["q_gL"]                       # s_gw
    ans[2] = f["p_ie"] - f["q_pL"]                               # s_p
    return ans
