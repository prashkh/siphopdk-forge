"""Calibrated models for routed waveguides: `waveguide`, `CalibratedWaveguideModel` and
`use_calibrated_routing`."""

import warnings

import numpy as np
import photonforge as pf
import pytest

import siphopdk
from siphopdk import _calibration as cal
from siphopdk.routing import _bend_angle

FREQS = [cal.REF_FREQUENCY * 0.99, cal.REF_FREQUENCY, cal.REF_FREQUENCY * 1.01]
RADIUS = {"SI_STRIP_O": 10.0, "SI_RIB_O": 15.0, "SIN_STRIP_O": 60.0}


@pytest.fixture(scope="module")
def tech():
    return siphopdk.siphopdk()


@pytest.fixture(autouse=True)
def clean_defaults():
    """Every test starts and ends with PhotonForge's own defaults."""
    saved = {k: dict(v) if isinstance(v, dict) else v for k, v in pf.config.default_kwargs.items()}
    yield
    pf.config.default_kwargs.clear()
    pf.config.default_kwargs.update(saved)


def s21(component):
    return component.s_matrix(FREQS, show_progress=False)[("P0@0", "P1@0")]


def make_route(tech, name, **kwargs):
    spec = tech.ports[name]
    return pf.parametric.route(port1=pf.Port((0, 0), 0, spec), port2=pf.Port((400, 300), 180, spec),
                               radius=RADIUS[name], technology=tech, **kwargs)


def test_waveguide_constants_match_the_calibration():
    assert siphopdk.waveguide("SI_STRIP_O").n_eff == cal.N_EFF_STRIP
    assert siphopdk.waveguide("SI_RIB_O").n_group == cal.N_GROUP_RIB
    assert siphopdk.waveguide("SIN_STRIP_O").propagation_loss == cal.LOSS_SIN
    wg = siphopdk.waveguide()
    assert (wg.port_spec, wg.bend_loss_90, wg.dn_dT, wg.reference_frequency) == (
        "SI_STRIP_O", cal.LOSS_BEND_90, cal.DN_DT, cal.REF_FREQUENCY)
    with pytest.raises(KeyError, match="SI_STRIP_O_TM"):
        siphopdk.waveguide("SI_STRIP_O_TM")


def test_waveguide_constants_are_read_only():
    with pytest.raises(Exception):
        siphopdk.waveguide().n_eff = 3.0


def test_cells_use_the_same_table(tech):
    for name, wg in siphopdk.WAVEGUIDES.items():
        model = siphopdk.straight(port_spec=name, technology=tech).active_model
        assert model.parametric_kwargs["n_eff"] == wg.n_eff
        assert model.parametric_kwargs["propagation_loss"] == wg.propagation_loss


@pytest.mark.parametrize("name", sorted(RADIUS))
def test_route_model_equals_the_calibrated_analytic_model(tech, name):
    """One model per route: drawn length, the guide's own constants, bend loss per 90°."""
    route = make_route(tech, name, model=siphopdk.CalibratedWaveguideModel())
    wg = siphopdk.waveguide(name)
    expected = wg.model(extra_loss=wg.bend_loss_90 * _bend_angle(route) / 90)
    assert _bend_angle(route) == 360.0
    assert np.allclose(s21(route), expected.s_matrix(route, FREQS, show_progress=False)[("P0@0", "P1@0")],
                       rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", sorted(RADIUS))
def test_use_calibrated_routing_sets_the_route_model(tech, name):
    with siphopdk.use_calibrated_routing(notice=False):
        route = make_route(tech, name)
    assert isinstance(route.active_model, siphopdk.CalibratedWaveguideModel)
    hand = make_route(tech, name, model=siphopdk.CalibratedWaveguideModel())
    assert np.allclose(s21(route), s21(hand), rtol=0, atol=1e-12)


def test_models_on_the_pieces_give_the_same_loss(tech):
    """routes=False keeps CircuitModel routes; every straight and bend gets the calibrated model,
    and the pieces' losses add up to the whole-route model's loss."""
    with siphopdk.use_calibrated_routing(routes=False, notice=False):
        pieces = make_route(tech, "SI_STRIP_O")
    assert isinstance(pieces.active_model, pf.CircuitModel)
    assert {type(r.component.active_model) for r in pieces.references} == {siphopdk.CalibratedWaveguideModel}
    # each piece on its own (no rotation, so no mode solves for phase corrections)
    piece_loss = sum(-20 * np.log10(abs(s21(r.component))) for r in pieces.references)
    whole = make_route(tech, "SI_STRIP_O", model=siphopdk.CalibratedWaveguideModel())
    assert np.allclose(piece_loss, -20 * np.log10(abs(s21(whole))), rtol=0, atol=1e-6)  # dB


def test_explicit_model_still_wins(tech):
    own = pf.AnalyticWaveguideModel(n_eff=2.0, n_group=4.0)
    with siphopdk.use_calibrated_routing(notice=False):
        route = make_route(tech, "SI_STRIP_O", model=own)
    assert route.active_model is own


def test_route_auto_gets_the_model(tech):
    chip = pf.Component("route_auto_test", technology=tech)
    a = chip.add_reference(siphopdk.straight(technology=tech))
    b = chip.add_reference(siphopdk.straight(technology=tech))
    b.rotate(180)
    b.translate((260, 160))
    with siphopdk.use_calibrated_routing(notice=False):
        auto = pf.parametric.route_auto(port1=(a, "P1"), port2=(b, "P1"), technology=tech)
    assert {type(r.component.active_model) for r in auto.references} == {siphopdk.CalibratedWaveguideModel}


def test_netlist_routes_get_the_model(tech):
    y = siphopdk.y_branch(technology=tech)
    with siphopdk.use_calibrated_routing(notice=False):
        mzi = pf.component_from_netlist({
            "name": "netlist_route_test",
            "instances": {"lower": y, "upper": {"component": y, "origin": (0, 40)}},
            "routes": [(("lower", "P1"), ("upper", "P2"), {"radius": 10})],
            "ports": [("lower", "P0"), ("upper", "P0")],
            "models": [pf.CircuitModel()],
        })
    routes = [r.component for r in mzi.references if (r.component.parametric_function or "").endswith(".route")]
    assert routes and all(isinstance(c.active_model, siphopdk.CalibratedWaveguideModel) for c in routes)


def test_restore_and_with_put_back_the_previous_defaults(tech):
    before = {k: dict(v) if isinstance(v, dict) else v for k, v in pf.config.default_kwargs.items()}
    handle = siphopdk.use_calibrated_routing(notice=False)
    assert "active" in repr(handle)
    handle.restore()
    assert "restored" in repr(handle)
    assert dict(pf.config.default_kwargs) == before
    with siphopdk.use_calibrated_routing(notice=False):
        pass
    assert dict(pf.config.default_kwargs) == before
    assert isinstance(make_route(tech, "SI_STRIP_O").active_model, pf.CircuitModel)


def test_restore_keeps_a_users_own_default():
    own = pf.AnalyticWaveguideModel(n_eff=2.0, n_group=4.0)
    pf.config.default_kwargs["bend"] = {"model": own, "euler_fraction": 0.3}
    with siphopdk.use_calibrated_routing(notice=False):
        assert pf.config.default_kwargs["bend"]["euler_fraction"] == 0.3
    assert pf.config.default_kwargs["bend"] == {"model": own, "euler_fraction": 0.3}


def test_notice_says_what_changed():
    with pytest.warns(UserWarning, match="CalibratedWaveguideModel") as record:
        siphopdk.use_calibrated_routing().restore()
    assert "route_auto(route_model=...)" in str(record[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        siphopdk.use_calibrated_routing(notice=False).restore()


def test_importing_siphopdk_changes_no_defaults():
    import subprocess
    import sys
    code = "import photonforge as pf, siphopdk; print(sorted(pf.config.default_kwargs))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_other_technologies_fall_back_with_a_warning(monkeypatch):
    basic = pf.basic_technology()
    spec = next(iter(basic.ports.values()))
    straight = pf.parametric.straight(port_spec=spec, length=10, technology=basic)
    # the fallback itself would run a mode solve; only the hand-over is checked here
    monkeypatch.setattr(pf.WaveguideModel, "start", lambda self, *args, **kwargs: "fallback")
    with pytest.warns(UserWarning, match="falls back to pf.WaveguideModel"):
        assert siphopdk.CalibratedWaveguideModel().start(straight, FREQS) == "fallback"


def test_bend_angle_comes_from_the_ports_not_the_name(tech):
    """Inside an x-reflected reference, CircuitModel hands the model a flattened copy whose
    parametric_function is None; the bend must still be found, or its loss is dropped."""
    for angle in (90.0, -90.0, 45.0):
        bend = pf.parametric.bend(port_spec=tech.ports["SI_STRIP_O"], radius=10, angle=angle,
                                  technology=tech)
        copy = pf.Component("unnamed_bend", technology=tech)
        for name, port in bend.ports.items():
            copy.add_port(port, name)
        assert copy.parametric_function is None
        assert _bend_angle(copy) == pytest.approx(abs(angle))
    straight = pf.parametric.straight(port_spec=tech.ports["SI_STRIP_O"], length=5, technology=tech)
    assert _bend_angle(straight) == 0.0


def test_route_model_round_trips_through_phf(tech, tmp_path):
    route = make_route(tech, "SI_RIB_O", model=siphopdk.CalibratedWaveguideModel())
    path = tmp_path / "route.phf"
    pf.write_phf(path, route)
    component = next(c for c in pf.load_phf(path)["components"] if c.name == route.name)
    assert isinstance(component.active_model, siphopdk.CalibratedWaveguideModel)
    assert np.allclose(s21(component), s21(route), rtol=0, atol=1e-12)
