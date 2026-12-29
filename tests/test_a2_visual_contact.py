# Copyright (c) 2026-2027 zh
"""A2 想象腿触地保守几何、短暂擦板及强冲击回归。"""

from types import SimpleNamespace

import mujoco
import torch

from src.assets.robots.a2.a2_robot import A2_XML
from src.tasks.locomotion.a2_visual.scene import leg_cover_radii, swept_overlap
from src.tasks.locomotion.go2_supermimic.rl.a2_tgi_model import A2ImpulseModel


def test_cover_radii_contain_leg_boxes_and_cylinders():
    model = mujoco.MjModel.from_xml_path(str(A2_XML))
    radii = leg_cover_radii(model)
    assert len(radii) == 4 * 7 * 3
    count = 0
    for i in range(model.ngeom):
        geom = model.geom(i)
        if not geom.name.endswith("_collision") or not any(x in geom.name for x in ("thigh", "calf")):
            continue
        if geom.type[0] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            small, long, _ = geom.size
            middle = 0.
        else:
            small, middle, long = sorted(geom.size)
        axial = torch.linspace(-long, long, 101, dtype=torch.float64)
        centers = torch.tensor([small-long, 0., long-small])
        distance = (axial[:, None]-centers).abs().amin(1)
        assert (distance.square()+small**2+middle**2).max() <= radii[3*count]**2+1.e-10
        count += 1
    assert count == 28


def test_swept_overlap_keeps_short_crossing_and_tangent():
    # 首尾均在板外，中途穿过 10 mm 薄板或刚好擦到板角时均保留。
    start = torch.tensor([[[0., 0., .3]], [[0., 0., .3]], [[0., .41, .3]], [[0., .43, .3]]])
    end = start.clone()
    end[[0, 2, 3], 0, 2] = .1
    boxes = torch.tensor([[[[0., 0., .195], [.1, .4, .005]], [[0., 0., .3], [0., 0., 0.]]]])
    keep = swept_overlap(start, end, torch.full((4, 1), .01), boxes)
    assert keep.tolist() == [True, False, True, False]


def test_gate_changes_only_floating_leg_peaks():
    forces = torch.randn(3, 13, 3)
    peak = torch.tensor([[6.], [8.], [100.]], requires_grad=True)
    geometry = SimpleNamespace(state=lambda s: s, physical=lambda *args, leg_peak: leg_peak,
                               unsupported=lambda s: 0, base_clearance=lambda s: 1)
    model = SimpleNamespace(task=SimpleNamespace(advance=lambda a, b, p: SimpleNamespace(
        context=torch.empty(3, 39), physical=p)), geometry=geometry, F0=100.,
        _inputs=lambda *x: x, _contact_step=lambda *x: (None, forces, None, torch.ones(3), None, peak))
    original, _, _ = A2ImpulseModel.transition(model, None, None)
    torch.testing.assert_close(original.physical, peak)
    geometry.possible_leg_contact = lambda a, b: torch.tensor([False, True, False])
    gated, _, _ = A2ImpulseModel.transition(model, None, None)
    torch.testing.assert_close(gated.physical[:, 0], torch.tensor([0., 8., 100.]))
    assert torch.equal(gated.context, forces.flatten(1))
    gated.physical.sum().backward()
    assert peak.grad[:, 0].tolist() == [0., 1., 1.]
