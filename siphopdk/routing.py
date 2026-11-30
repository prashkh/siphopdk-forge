"""Calibrated models for the waveguides that the PhotonForge routers draw.

The routers (`pf.parametric.route`, `route_auto`, `route_l`, `route_u`, `route_z` and the
netlist routes) build their waveguides from `pf.parametric.straight`, `bend` and `s_bend`,
whose default model is a mode-solver `WaveguideModel`. This module gives those waveguides the
same calibrated constants as the PDK's own `straight` and `bend` cells.

    wg = siphopdk.waveguide("SI_RIB_O")      # calibrated constants: wg.n_eff, wg.n_group, ...
    siphopdk.use_calibrated_routing()        # every route from here on uses them

or, for a single route:

    pf.parametric.route(..., model=siphopdk.CalibratedWaveguideModel())
"""

import dataclasses
import warnings

import photonforge as pf

from . import _calibration as cal

__all__ = [
    "CalibratedWaveguideModel",
    "Waveguide",
    "WAVEGUIDES",
    "use_calibrated_routing",
    "waveguide",
]


@dataclasses.dataclass(frozen=True)
class Waveguide:
    """Calibrated constants of one SiPhoPDK waveguide cross-section.

    Attributes:
        port_spec: Name of the port specification in the SiPhoPDK technology.
        n_eff: Effective index at `reference_frequency`.
        n_group: Group index at `reference_frequency`.
        propagation_loss: Propagation loss in dB/µm.
        bend_loss_90: Excess loss of a 90° bend in dB, scaled linearly with the angle.
        dn_dT: Thermo-optic coefficient of the effective index, 1/K.
        reference_frequency: Frequency at which the indices are given, Hz.
    """

    port_spec: str
    n_eff: float
    n_group: float
    propagation_loss: float
    bend_loss_90: float = cal.LOSS_BEND_90
    dn_dT: float = cal.DN_DT
    reference_frequency: float = cal.REF_FREQUENCY

    def model(self, *, length=None, extra_loss=0.0, **kwargs) -> pf.AnalyticWaveguideModel:
        """An `AnalyticWaveguideModel` with these constants.

        With `length=None` the model measures the drawn path with `pf.route_length`.
        """
        return pf.AnalyticWaveguideModel(
            n_eff=self.n_eff,
            n_group=self.n_group,
            length=length,
            propagation_loss=self.propagation_loss,
            extra_loss=extra_loss,
            reference_frequency=self.reference_frequency,
            **kwargs,
        )


_STRIP = dict(n_eff=cal.N_EFF_STRIP, n_group=cal.N_GROUP_STRIP, propagation_loss=cal.LOSS_STRIP)

#: Calibrated waveguides, keyed by port specification name.
WAVEGUIDES = {
    "SI_STRIP_O": Waveguide("SI_STRIP_O", **_STRIP),
    "SI_RIB_O": Waveguide("SI_RIB_O", cal.N_EFF_RIB, cal.N_GROUP_RIB, cal.LOSS_RIB),
    # The wide and multimode strips carry the 400 nm strip constants, as in cells._GUIDE.
    "SI_WIDE_O": Waveguide("SI_WIDE_O", **_STRIP),
    "SI_MM_O": Waveguide("SI_MM_O", **_STRIP),
    "SIN_STRIP_O": Waveguide("SIN_STRIP_O", cal.N_EFF_SIN, cal.N_GROUP_SIN, cal.LOSS_SIN),
}


def waveguide(port_spec: str = "SI_STRIP_O") -> Waveguide:
    """Calibrated constants of a SiPhoPDK waveguide.

    >>> siphopdk.waveguide("SI_RIB_O").n_eff
    2.7856
    """
    try:
        return WAVEGUIDES[port_spec]
    except KeyError:
        raise KeyError(
            f"SiPhoPDK has no calibrated waveguide {port_spec!r}; "
            f"calibrated ones are {sorted(WAVEGUIDES)}"
        ) from None


def _port_spec_name(component):
    """Name of the SiPhoPDK port spec of a waveguide component, or None."""
    technology = component.technology
    if technology is None or technology.name != "SiPhoPDK":
        return None
    ports = list(component.ports.values())
    if not ports:
        return None
    spec = ports[0].spec
    for name, candidate in technology.ports.items():
        if name in WAVEGUIDES and (candidate == spec or candidate == spec.inverted()):
            return name
    return None


def _bend_angle(component) -> float:
    """Total turning angle in degrees of the bends in a waveguide or route.

    A leaf waveguide's turn is read from its two port directions, not from
    `parametric_function`: inside an x-reflected reference the CircuitModel hands the model a
    flattened copy whose `parametric_function` is None, and a bend found by name lost its bend
    loss there.
    """
    if component.references:
        return sum(_bend_angle(reference.component) for reference in component.references)
    ports = list(component.ports.values())
    if len(ports) != 2:
        return 0.0
    between = abs(ports[0].input_direction - ports[1].input_direction) % 360.0
    between = min(between, 360.0 - between)
    return round(180.0 - between, 9)


class CalibratedWaveguideModel(pf.Model):
    """Analytic model of a SiPhoPDK waveguide, a bend or a whole route.

    The constants come from the port spec of the modelled component, so one instance serves the
    strip, rib and nitride guides. The length is the drawn path length (`pf.route_length`), and
    each bend adds `bend_loss_90` per 90°.

    A component that is not on a calibrated SiPhoPDK port spec falls back to
    `pf.WaveguideModel` with a warning, so the model is safe on any technology.

    Args:
        bend_loss_90: Excess loss per 90° of bend, dB. `None` uses the PDK value.
    """

    def __init__(self, bend_loss_90: float | None = None):
        super().__init__(bend_loss_90=bend_loss_90)

    def start(self, component, frequencies, **kwargs):
        name = _port_spec_name(component)
        if name is None:
            warnings.warn(
                f"{component.name!r} is not on a calibrated SiPhoPDK waveguide; "
                "CalibratedWaveguideModel falls back to pf.WaveguideModel.",
                stacklevel=2,
            )
            return pf.WaveguideModel().start(component, frequencies, **kwargs)
        wg = WAVEGUIDES[name]
        bend_loss_90 = self.parametric_kwargs["bend_loss_90"]
        if bend_loss_90 is None:
            bend_loss_90 = wg.bend_loss_90
        extra_loss = bend_loss_90 * _bend_angle(component) / 90.0
        return wg.model(extra_loss=extra_loss).start(component, frequencies, **kwargs)


pf.register_model_class(CalibratedWaveguideModel)


# Functions whose default model, and the kwarg that holds it, use_calibrated_routing sets.
_ROUTING_DEFAULTS = {
    "straight": "model",
    "bend": "model",
    "s_bend": "model",
    "route": "model",
    "route_s_bend": "model",
    "route_l": "route_model",
    "route_u": "route_model",
    "route_z": "route_model",
    "route_auto": "route_model",
}


class _RoutingDefaults:
    """Handle returned by `use_calibrated_routing`: a context manager that restores."""

    def __init__(self, previous):
        self._previous = previous

    def restore(self):
        """Put back the default models that were set before."""
        for function, (kwarg, value) in self._previous.items():
            defaults = pf.config.default_kwargs.get(function)
            if not isinstance(defaults, dict):
                continue
            if value is None:
                defaults.pop(kwarg, None)
                if not defaults:
                    pf.config.default_kwargs.pop(function)
            else:
                defaults[kwarg] = value
        self._previous = {}

    def __repr__(self):
        state = "active" if self._previous else "restored"
        return f"<SiPhoPDK calibrated routing: {state}>"

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()


def use_calibrated_routing(*, routes: bool = True, notice: bool = True) -> _RoutingDefaults:
    """Make the PhotonForge routers use SiPhoPDK's calibrated waveguide models.

    Sets the default `model` of `pf.parametric.straight`, `bend` and `s_bend` (and, with
    `routes=True`, of whole routes) in `pf.config.default_kwargs` to a
    `CalibratedWaveguideModel`. A model passed explicitly still wins. Components on other
    technologies fall back to `pf.WaveguideModel`.

    Args:
        routes: Also give each route a single model for its whole length, instead of a
          `CircuitModel` over its pieces. Faster, and needs no mode solves for the rotated
          pieces inside a route.
        notice: Emit a warning that says what was changed.

    Returns:
        A handle: call `.restore()`, or use it in a `with` statement, to undo the change.
    """
    model = CalibratedWaveguideModel()
    previous = {}
    for function, kwarg in _ROUTING_DEFAULTS.items():
        if not routes and function.startswith("route"):
            continue
        defaults = pf.config.default_kwargs.setdefault(function, {})
        previous[function] = (kwarg, defaults.get(kwarg))
        defaults[kwarg] = model
    if notice:
        changed = ", ".join(f"{f}({k}=...)" for f, (k, _) in previous.items())
        warnings.warn(
            "SiPhoPDK set the default waveguide model of the PhotonForge routers to "
            f"CalibratedWaveguideModel: {changed}. Call .restore() on the returned handle to "
            "undo.",
            stacklevel=2,
        )
    return _RoutingDefaults(previous)
