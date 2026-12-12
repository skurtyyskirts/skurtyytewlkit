"""
* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
* SPDX-License-Identifier: Apache-2.0
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* https://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
"""

import contextlib
from unittest import mock

import numpy as np
import omni.kit.test
from lightspeed.trex.scatter.core import move as move_module
from lightspeed.trex.scatter.core.constants import (
    SCATTER_ORIGIN_ATTR,
    SCATTER_TRANSFORM_KEY_ATTR,
    SCATTER_TURN_ATTR,
    SCATTER_YAW_ATTR,
)
from lightspeed.trex.scatter.core.move import MoveOutcome, ScopeDragSession, move_scope, prepare_move, scope_pivot
from lightspeed.trex.scatter.core.sampling import turn_matrix, turn_to_degrees
from lightspeed.trex.scatter.core.placement import PlacementTransform, author_placement_transforms, remove_placements
from lightspeed.trex.scatter.core.reapply import reapply_transforms
from lightspeed.trex.scatter.core.sampling import twist_degrees
from lightspeed.trex.scatter.core.settings import ScatterBrushSettings
from lightspeed.trex.scatter.core.targets import build_prototype_target
from lightspeed.trex.scatter.core.tests.unit.test_reapply import (
    _HALF_SIZE,
    _INSTANCE_ROOT,
    _MESH_PATH,
    _PROTOTYPE_ROOT,
    _ScatterStageTestCase,
    _asset,
    _scope_of,
    _settings,
)
from pxr import Gf, Sdf, UsdGeom

_PARENT_OFFSET_X = 100.0
# The capture folded into a ridge, in the space of the instance that parents it: a near face rising along X and Y
# under the patch, and past the crease at ``_CREASE_X`` a far face falling away along X. Neither face is square to the
# stage up axis and the two do not tilt about one axis, so settling a placement from one onto the other twists it
# about the new normal unless the settle is the one a recompose makes.
_CREASE_X = 150.0
_NEAR_RISE = 0.3
_FAR_RISE = -0.25
_SIDE_RISE = 0.2
_RIDGE_EXTENT = (-500.0, 800.0)
_NEAR_NORMAL = Gf.Vec3d(-_NEAR_RISE, -_SIDE_RISE, 1.0).GetNormalized()
_FAR_NORMAL = Gf.Vec3d(-_FAR_RISE, -_SIDE_RISE, 1.0).GetNormalized()
# Far enough to carry the patch, painted within 50 of the parent's origin, well past the crease onto the far face.
_ACROSS_THE_CREASE = 300.0
# A turn about all three axes, so that a settle applied on the wrong side of it shows.
_RECORDED_TURN = (10.0, -20.0, 35.0)
# A stroke direction in the parent's space that lies along neither horizontal axis, so a yaw taken from it shows.
_STROKE_HEADING = Gf.Vec3d(1.0, 0.5, 0.0)
# Degrees, or stage units, within which a recompose gives back what a drag left: rotateXYZ is authored as floats.
_SAME_OP = 1e-4


def _translate(x: float, y: float, z: float) -> Gf.Matrix4d:
    """A drag that only slides the patch."""
    return Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z))


def _yaw(degrees: float, pivot: Gf.Vec3d) -> Gf.Matrix4d:
    """A drag that turns the patch about the stage up axis through a pivot."""
    to_origin = Gf.Matrix4d().SetTranslate(-pivot)
    spin = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), degrees))
    return to_origin * spin * Gf.Matrix4d().SetTranslate(pivot)


def _tilt(degrees: float, pivot: Gf.Vec3d) -> Gf.Matrix4d:
    """A drag that tips the patch over about the world X axis through a pivot."""
    to_origin = Gf.Matrix4d().SetTranslate(-pivot)
    tip = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), degrees))
    return to_origin * tip * Gf.Matrix4d().SetTranslate(pivot)


def _rotation_of(rotate_xyz) -> Gf.Matrix4d:
    """The rotation a placement's rotateXYZ op applies."""
    return (
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.XAxis(), rotate_xyz[0]))
        * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.YAxis(), rotate_xyz[1]))
        * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), rotate_xyz[2]))
    )


def _up_of(rotate_xyz) -> Gf.Vec3d:
    """The direction a placement's own up axis points once the rotateXYZ it authors is applied."""
    return _rotation_of(rotate_xyz).TransformDir(Gf.Vec3d.ZAxis()).GetNormalized()


def _degrees_between(rotate_xyz, other_xyz) -> float:
    """How far apart, in degrees, the rotations two rotateXYZ ops apply are, whatever angles spell them."""
    angle = (_rotation_of(rotate_xyz).GetInverse() * _rotation_of(other_xyz)).ExtractRotation().GetAngle() % 360.0
    return min(angle, 360.0 - angle)


def _ridge_height(x: float, y: float) -> float:
    """Height of the ridge at a parent-space point: the near face up to the crease, the far face past it."""
    return _NEAR_RISE * min(x, _CREASE_X) + _FAR_RISE * max(x - _CREASE_X, 0.0) + _SIDE_RISE * y


class _MoveTestCase(_ScatterStageTestCase):
    """The two-patch scatter stage, with helpers for reading and driving a gizmo drag."""

    def positions(self, paths: list[str]) -> list[tuple]:
        """Return the authored translation of every placement."""
        return [self.authored(path)[0] for path in paths]

    def attribute(self, path: str, name: str):
        """Return an authored attribute of a placement, or None when it authors none."""
        attribute = self.layer.GetPrimAtPath(Sdf.Path(path)).attributes.get(name)
        return None if attribute is None else attribute.default

    def drag(self, delta: Gf.Matrix4d, paths: list[str], conform: bool = True) -> MoveOutcome:
        """Move the placements by a delta and author the result, as a gizmo drag does."""
        _before, after, outcome = move_scope(
            self.stage, self.layer, _scope_of(paths), delta, self.cache, conform=conform
        )
        author_placement_transforms(self.layer, after)
        return outcome

    def record_surface_normal(self, path: str, normal: Gf.Vec3d) -> None:
        """Rewrite the normal of the surface a placement recorded, leaving its point and its heading alone."""
        spec = self.layer.GetPrimAtPath(Sdf.Path(path))
        unit = normal.GetNormalized()
        values = list(spec.attributes[SCATTER_ORIGIN_ATTR].default)
        values[3:6] = [unit[0], unit[1], unit[2]]
        spec.attributes[SCATTER_ORIGIN_ATTR].default = values

    def recorded_normal(self, path: str) -> Gf.Vec3d:
        """Return the normal of the surface a placement recorded."""
        return Gf.Vec3d(*self.attribute(path, SCATTER_ORIGIN_ATTR)[3:6])

    def record_heading(self, paths: list[str], heading: Gf.Vec3d) -> None:
        """Give the surface every placement recorded a stroke heading, as a stamp painted along a stroke records."""
        for path in paths:
            spec = self.layer.GetPrimAtPath(Sdf.Path(path))
            values = list(spec.attributes[SCATTER_ORIGIN_ATTR].default)[:6]
            spec.attributes[SCATTER_ORIGIN_ATTR].default = values + [heading[0], heading[1], heading[2]]

    def fold_the_capture_into_a_ridge(self) -> None:
        """Replace the flat capture quad with the two faces of the ridge, wound to face up like the quad was."""
        low, high = _RIDGE_EXTENT
        corners = [
            (low, -_HALF_SIZE),
            (_CREASE_X, -_HALF_SIZE),
            (_CREASE_X, _HALF_SIZE),
            (low, _HALF_SIZE),
            (_CREASE_X, -_HALF_SIZE),
            (high, -_HALF_SIZE),
            (high, _HALF_SIZE),
            (_CREASE_X, _HALF_SIZE),
        ]
        mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(_MESH_PATH))
        mesh.GetPointsAttr().Set([(x, y, _ridge_height(x, y)) for x, y in corners])
        mesh.GetFaceVertexCountsAttr().Set([4, 4])
        mesh.GetFaceVertexIndicesAttr().Set(list(range(len(corners))))

    def stand_on_the_near_face(
        self,
        paths: list[str],
        settings: ScatterBrushSettings | None = None,
        turn: tuple[float, float, float] | None = None,
        heading: Gf.Vec3d | None = None,
    ) -> None:
        """Record the near face of the ridge under every placement and recompose it there, as painting it there would.

        Args:
            paths: Placements to stand on the near face, each where it already stands in X and Y.
            settings: Settings to recompose them with, the brush's test settings when None.
            turn: Whole turn to record on top, or None to record none.
            heading: Stroke heading to record with the surface, or None to record none.
        """
        transforms = []
        for path in paths:
            translate, rotate_xyz, scale = self.authored(path)
            x, y = translate[0], translate[1]
            origin = (x, y, _ridge_height(x, y), _NEAR_NORMAL[0], _NEAR_NORMAL[1], _NEAR_NORMAL[2])
            if heading is not None:
                origin += (heading[0], heading[1], heading[2])
            transforms.append(PlacementTransform(path, translate, rotate_xyz, scale, origin=origin, turn=turn))
        author_placement_transforms(self.layer, transforms)
        self.reapply(_settings() if settings is None else settings, paths)

    def across_the_crease(self) -> Gf.Matrix4d:
        """A slide carrying the patch from the near face of the ridge onto the far one, along the ridge's own X axis."""
        parent_world = build_prototype_target(self.stage, Sdf.Path(_PROTOTYPE_ROOT)).parent_world
        return _translate(*parent_world.TransformDir(Gf.Vec3d(_ACROSS_THE_CREASE, 0.0, 0.0)))

    def recompose(self, paths: list[str], settings: ScatterBrushSettings) -> list[PlacementTransform]:
        """Return what a settings change to ``settings`` would author for the placements, without authoring it."""
        _before, after, _outcome = reapply_transforms(
            self.stage, self.layer, _scope_of(paths), settings, [_asset()], self.cache
        )
        return after

    def assert_recomposed_to(self, recomposed: list[PlacementTransform], authored: list[tuple]) -> None:
        """Assert that every recomposed placement authors the ops the layer holds for it, to within float rounding."""
        self.assertEqual(len(recomposed), len(authored))
        for transform, (translate, rotate_xyz, scale) in zip(recomposed, authored):
            for now, was in zip((*transform.translate, *transform.scale), (*translate, *scale)):
                self.assertAlmostEqual(now, was, delta=_SAME_OP, msg=transform.prim_path)
            self.assertLess(_degrees_between(transform.rotate_xyz, rotate_xyz), _SAME_OP, transform.prim_path)

    def assert_on_the_far_face(self, paths: list[str]) -> None:
        """Assert that every placement recorded the far face of the ridge, so the slide did cross the crease."""
        for path in paths:
            self.assertLess((self.recorded_normal(path) - _FAR_NORMAL).GetLength(), 1e-6, path)


class TestScopePivot(_MoveTestCase):
    async def test_pivot_sits_at_the_centre_of_the_patch_in_world_space(self):
        # Arrange
        positions = [self.authored(path)[0] for path in self.grass]
        expected_x = (min(p[0] for p in positions) + max(p[0] for p in positions)) * 0.5 + _PARENT_OFFSET_X

        # Act
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))

        # Assert
        self.assertAlmostEqual(pivot[0], expected_x, places=6)

    async def test_pivot_of_an_empty_scope_is_none(self):
        # Arrange
        scope = _scope_of([])

        # Act
        pivot = scope_pivot(self.stage, self.layer, scope)

        # Assert
        self.assertIsNone(pivot)


class TestMoveScope(_MoveTestCase):
    async def test_dragging_slides_every_placement_by_the_delta(self):
        # Arrange
        before = self.positions(self.grass)

        # Act
        outcome = self.drag(_translate(30.0, 40.0, 0.0), self.grass)

        # Assert
        self.assertEqual(outcome.moved, len(self.grass))
        moved = [(new[0] - old[0], new[1] - old[1]) for new, old in zip(self.positions(self.grass), before)]
        self.assertTrue(all(abs(dx - 30.0) < 1e-6 and abs(dy - 40.0) < 1e-6 for dx, dy in moved))

    async def test_dragging_settles_every_placement_back_onto_the_flat_surface(self):
        # Arrange
        before = self.positions(self.grass)

        # Act
        outcome = self.drag(_translate(30.0, 0.0, 250.0), self.grass)

        # Assert - the quad is flat at z=0, so the upward part of the drag is settled away
        self.assertEqual(outcome.settled, len(self.grass))
        self.assertEqual([p[2] for p in self.positions(self.grass)], [p[2] for p in before])

    async def test_dragging_never_touches_a_placement_outside_the_scope(self):
        # Arrange
        untouched = [self.authored(path) for path in self.glass]

        # Act
        self.drag(_translate(75.0, -20.0, 0.0), self.grass)

        # Assert
        self.assertEqual([self.authored(path) for path in self.glass], untouched)

    async def test_dragging_leaves_every_placement_the_size_it_was(self):
        # Arrange
        before = [self.authored(path)[2] for path in self.grass]

        # Act
        self.drag(_translate(30.0, 40.0, 0.0), self.grass)

        # Assert
        self.assertEqual([self.authored(path)[2] for path in self.grass], before)

    async def test_turning_the_patch_leaves_every_placement_where_it_stands(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        before = self.positions(self.grass)

        # Act
        self.drag(_yaw(90.0, pivot), self.grass)

        # Assert - a turn aims the patch where it is; it does not carry it around the gizmo
        self.assertEqual(self.positions(self.grass), before)

    async def test_turning_the_patch_records_the_turn_so_a_later_settings_change_keeps_it(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))

        # Act
        self.drag(_yaw(90.0, pivot), self.grass)

        # Assert - recorded as a whole turn, so a tilt survives the recompose as well as a yaw does
        recorded = [self.attribute(path, SCATTER_TURN_ATTR) for path in self.grass]
        self.assertTrue(all(abs(value[2] - 90.0) < 1e-4 for value in recorded), recorded)

    async def test_a_settings_change_after_a_turn_leaves_the_patch_turned(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        self.drag(_yaw(90.0, pivot), self.grass)
        turned = [self.authored(path)[1] for path in self.grass]

        # Act
        self.reapply(_settings(), self.grass)

        # Assert
        self.assertEqual([self.authored(path)[1] for path in self.grass], turned)

    async def test_tipping_the_patch_leaves_its_placements_tipped(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))

        # Act
        self.drag(_tilt(90.0, pivot), self.grass)

        # Assert - a quarter turn about X lays every placement's up axis flat instead of standing it back up
        ups = [_up_of(self.authored(path)[1]) for path in self.grass]
        self.assertTrue(all(abs(up[2]) < 1e-4 for up in ups), [tuple(up) for up in ups])

    async def test_tipping_the_patch_leaves_every_placement_on_the_ground_where_it_stands(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        before = self.positions(self.grass)

        # Act
        self.drag(_tilt(90.0, pivot), self.grass)

        # Assert - orbiting the gizmo would swing the far side of the patch up into the air and drop it elsewhere
        self.assertEqual(self.positions(self.grass), before)

    async def test_turning_the_patch_leaves_the_surface_each_placement_recorded_alone(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        before = [tuple(self.attribute(path, SCATTER_ORIGIN_ATTR))[:6] for path in self.grass]

        # Act
        self.drag(_tilt(45.0, pivot), self.grass)

        # Assert - nothing was projected, so the ground each placement stands on is the one it already recorded
        self.assertEqual([tuple(self.attribute(path, SCATTER_ORIGIN_ATTR))[:6] for path in self.grass], before)

    async def test_sliding_a_patch_with_conform_off_leaves_its_placements_pointing_where_they_were(self):
        # Arrange - it recorded a sloped surface, so conforming it to the flat quad would turn it
        sloped = self.grass[0]
        self.record_surface_normal(sloped, Gf.Vec3d(0.0, 0.6, 0.8))
        before = self.authored(sloped)[1]

        # Act
        self.drag(_translate(30.0, 0.0, 0.0), [sloped], conform=False)

        # Assert
        self.assertEqual(self.authored(sloped)[1], before)

    async def test_sliding_a_patch_with_conform_on_turns_its_placements_onto_the_surface_they_land_on(self):
        # Arrange
        sloped = self.grass[0]
        self.record_surface_normal(sloped, Gf.Vec3d(0.0, 0.6, 0.8))
        before = self.authored(sloped)[1]

        # Act
        self.drag(_translate(30.0, 0.0, 0.0), [sloped], conform=True)

        # Assert
        self.assertNotEqual(self.authored(sloped)[1], before)

    async def test_sliding_with_conform_over_a_capture_wound_the_other_way_round_keeps_every_placement_upright(self):
        # Arrange - the patch was painted on the side facing up, while the capture's own normals point into the ground
        self.wind_the_capture_the_other_way_round()
        normals = [self.recorded_normal(path) for path in self.grass]
        ups = [_up_of(self.authored(path)[1]) for path in self.grass]

        # Act
        outcome = self.drag(_translate(30.0, 40.0, 0.0), self.grass, conform=True)

        # Assert - still standing on the side it was painted on, not turned over onto its head under the floor
        self.assertEqual(outcome.settled, len(self.grass))
        for path, normal, up in zip(self.grass, normals, ups):
            self.assertGreater(Gf.Dot(self.recorded_normal(path), normal), 0.0, path)
            self.assertGreater(Gf.Dot(_up_of(self.authored(path)[1]), up), 0.999, path)

    async def test_dragging_a_placement_without_a_surface_over_a_reversed_capture_records_a_surface_facing_up(self):
        # Arrange - painted before surfaces were recorded, on a capture whose own normals point into the ground
        legacy = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(legacy))
        spec.RemoveProperty(spec.attributes[SCATTER_ORIGIN_ATTR])
        self.wind_the_capture_the_other_way_round()

        # Act
        outcome = self.drag(_translate(30.0, 0.0, 0.0), [legacy])

        # Assert - with no side of its own to keep, it takes the side a flood paints: the one facing the stage up axis
        self.assertEqual(outcome.recovered, 1)
        self.assertGreater(self.recorded_normal(legacy)[2], 0.999)

    async def test_dragging_moves_the_recorded_surface_with_the_placement(self):
        # Arrange
        before = [self.attribute(path, SCATTER_ORIGIN_ATTR)[0] for path in self.grass]

        # Act
        self.drag(_translate(30.0, 0.0, 0.0), self.grass)

        # Assert
        after = [self.attribute(path, SCATTER_ORIGIN_ATTR)[0] for path in self.grass]
        self.assertTrue(all(abs(new - old - 30.0) < 1e-6 for new, old in zip(after, before)))

    async def test_a_settings_change_after_a_drag_recomposes_the_patch_where_it_now_sits(self):
        # Arrange
        self.drag(_translate(30.0, 40.0, 0.0), self.grass)
        dragged = self.positions(self.grass)

        # Act
        self.reapply(_settings(), self.grass)

        # Assert
        self.assertEqual(self.positions(self.grass), dragged)

    async def test_dragging_does_not_resize_a_patch_when_the_window_settings_have_moved_on(self):
        # Arrange - the panel now says something very different from what painted this patch
        before = [self.authored(path)[2] for path in self.grass]

        # Act
        self.drag(_translate(30.0, 0.0, 0.0), self.grass)

        # Assert - a move transforms what is there, it never re-derives from the settings
        self.assertEqual([self.authored(path)[2] for path in self.grass], before)

    async def test_a_hand_edited_placement_travels_with_the_patch_and_stays_the_users(self):
        # Arrange
        nudged = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(nudged))
        moved_by_hand = Gf.Vec3d(*self.authored(nudged)[0]) + Gf.Vec3d(0.0, 0.0, 12.0)
        spec.attributes["xformOp:translate"].default = moved_by_hand
        stale_key = self.attribute(nudged, SCATTER_TRANSFORM_KEY_ATTR)

        # Act
        outcome = self.drag(_translate(30.0, 0.0, 0.0), self.grass)

        # Assert - it followed the drag, and its checksum is still the stale one that marks it as hand-edited
        self.assertEqual(outcome.hand_edited, 1)
        self.assertAlmostEqual(self.authored(nudged)[0][0], moved_by_hand[0] + 30.0, places=6)
        self.assertEqual(self.attribute(nudged, SCATTER_TRANSFORM_KEY_ATTR), stale_key)

    async def test_a_later_settings_change_still_leaves_a_dragged_hand_edited_placement_alone(self):
        # Arrange
        nudged = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(nudged))
        spec.attributes["xformOp:translate"].default = Gf.Vec3d(*self.authored(nudged)[0]) + Gf.Vec3d(0.0, 0.0, 12.0)
        self.drag(_translate(30.0, 0.0, 0.0), self.grass)

        # Act
        outcome = self.reapply(_settings(size_min=80.0, size_max=80.0), self.grass)

        # Assert
        self.assertEqual(outcome.hand_edited, 1)

    async def test_dragging_gives_a_placement_that_recorded_no_surface_one_of_its_own(self):
        # Arrange
        legacy = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(legacy))
        spec.RemoveProperty(spec.attributes[SCATTER_ORIGIN_ATTR])

        # Act
        outcome = self.drag(_translate(30.0, 0.0, 0.0), [legacy])

        # Assert
        self.assertEqual(outcome.recovered, 1)
        self.assertEqual(len(self.attribute(legacy, SCATTER_ORIGIN_ATTR)), 6)

    async def test_dragging_a_placement_no_surface_can_be_found_for_on_a_y_up_stage_stands_it_on_the_y_axis(self):
        # Arrange - no surface recorded and none in reach, so the stage up axis stands in for the surface normal
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.y)
        legacy = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(legacy))
        spec.RemoveProperty(spec.attributes[SCATTER_ORIGIN_ATTR])
        cache = mock.Mock()
        cache.get.return_value = None
        cache.closest_point.return_value = None
        cache.closest_points.return_value = (np.zeros((1, 3)), np.zeros((1, 3)), np.zeros(1, dtype=bool))

        # Act
        _before, after, outcome = move_scope(
            self.stage, self.layer, _scope_of([legacy]), _translate(30.0, 0.0, 0.0), cache
        )

        # Assert
        self.assertEqual(outcome.unsettled, 1)
        np.testing.assert_allclose(after[0].origin[3:6], [0.0, 1.0, 0.0], atol=1e-12)

    async def test_undoing_a_drag_restores_the_transform_the_surface_and_the_turn_together(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        original = [self.authored(path) for path in self.grass]
        origins = [tuple(self.attribute(path, SCATTER_ORIGIN_ATTR)) for path in self.grass]
        before, after, _outcome = move_scope(
            self.stage, self.layer, _scope_of(self.grass), _yaw(45.0, pivot), self.cache
        )
        author_placement_transforms(self.layer, after)

        # Act
        author_placement_transforms(self.layer, before)

        # Assert
        self.assertEqual([self.authored(path) for path in self.grass], original)
        self.assertEqual([tuple(self.attribute(path, SCATTER_ORIGIN_ATTR)) for path in self.grass], origins)
        self.assertTrue(all(abs(self.attribute(path, SCATTER_YAW_ATTR)) < 1e-9 for path in self.grass))

    async def test_a_reapply_after_an_undone_drag_puts_the_patch_where_it_started(self):
        # Arrange
        original = self.positions(self.grass)
        before, after, _outcome = move_scope(
            self.stage, self.layer, _scope_of(self.grass), _translate(200.0, 0.0, 0.0), self.cache
        )
        author_placement_transforms(self.layer, after)
        author_placement_transforms(self.layer, before)

        # Act
        self.reapply(_settings(), self.grass)

        # Assert
        self.assertEqual(self.positions(self.grass), original)

    async def test_dragging_counts_a_placement_with_no_opinion_in_the_layer_as_foreign(self):
        # Arrange
        missing = f"{self.grass[0].rsplit('/', 1)[0]}/s_ffffffffffff"

        # Act
        outcome = self.drag(_translate(30.0, 0.0, 0.0), [missing])

        # Assert
        self.assertEqual(outcome.foreign_layer, 1)
        self.assertEqual(outcome.moved, 0)


class TestMoveHelpers(omni.kit.test.AsyncTestCase):
    async def test_twist_degrees_of_a_turn_about_the_axis_is_that_turn(self):
        # Arrange
        rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), 35.0)

        # Act
        twist = twist_degrees(rotation, Gf.Vec3d.ZAxis())

        # Assert
        self.assertAlmostEqual(twist, 35.0, places=6)

    async def test_twist_degrees_of_a_turn_across_the_axis_is_zero(self):
        # Arrange
        rotation = Gf.Rotation(Gf.Vec3d.XAxis(), 60.0)

        # Act
        twist = twist_degrees(rotation, Gf.Vec3d.ZAxis())

        # Assert
        self.assertAlmostEqual(twist, 0.0, places=6)

    async def test_twist_degrees_reports_the_direction_of_the_turn(self):
        # Arrange
        rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), -50.0)

        # Act
        twist = twist_degrees(rotation, Gf.Vec3d.ZAxis())

        # Assert
        self.assertAlmostEqual(twist, -50.0, places=6)

    async def test_twist_degrees_about_a_zero_axis_is_zero(self):
        # Arrange
        rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), 35.0)

        # Act
        twist = twist_degrees(rotation, Gf.Vec3d(0.0, 0.0, 0.0))

        # Assert
        self.assertEqual(twist, 0.0)

    async def test_outcome_describe_reports_only_what_did_not_simply_move(self):
        # Arrange
        outcome = MoveOutcome(moved=10, settled=8, unsettled=2, hand_edited=1)

        # Act
        description = outcome.describe()

        # Assert
        self.assertEqual(description, "2 could not reach the surface; 1 hand-edited kept their own transform")

    async def test_outcome_describe_of_a_clean_drag_is_empty(self):
        # Arrange
        outcome = MoveOutcome(moved=10, settled=10)

        # Act
        description = outcome.describe()

        # Assert
        self.assertEqual(description, "")


class TestMoveAndReapplyTogether(_MoveTestCase):
    async def test_a_drag_then_a_resize_keeps_the_patch_where_it_was_dragged(self):
        # Arrange
        self.drag(_translate(120.0, -35.0, 0.0), self.grass)
        dragged = self.positions(self.grass)

        # Act
        _before, after, _outcome = reapply_transforms(
            self.stage,
            self.layer,
            _scope_of(self.grass),
            _settings(size_min=50.0, size_max=50.0),
            [_asset()],
            self.cache,
        )
        author_placement_transforms(self.layer, after)

        # Assert
        self.assertEqual(self.positions(self.grass), dragged)

    async def test_a_recompose_after_a_conforming_slide_onto_another_slope_gives_back_what_the_slide_left(self):
        # Arrange - standing on the near face of the ridge as painting it there would have left it, then slid over
        self.fold_the_capture_into_a_ridge()
        self.stand_on_the_near_face(self.grass)
        self.drag(self.across_the_crease(), self.grass, conform=True)
        slid = [self.authored(path) for path in self.grass]

        # Act
        recomposed = self.recompose(self.grass, _settings())

        # Assert - the settings it was painted with change nothing: the slide stood it on the slope once, not twice
        self.assert_on_the_far_face(self.grass)
        self.assert_recomposed_to(recomposed, slid)

    async def test_a_recompose_after_a_conforming_slide_of_a_turned_patch_gives_back_what_the_slide_left(self):
        # Arrange - the turn a recompose applies last, on top of the slope it stands the placement on
        self.fold_the_capture_into_a_ridge()
        self.stand_on_the_near_face(self.grass, turn=_RECORDED_TURN)
        self.drag(self.across_the_crease(), self.grass, conform=True)
        slid = [self.authored(path) for path in self.grass]

        # Act
        recomposed = self.recompose(self.grass, _settings())

        # Assert
        self.assert_on_the_far_face(self.grass)
        self.assert_recomposed_to(recomposed, slid)


class TestTurningUnderARotatedInstance(_MoveTestCase):
    """A turn must aim every placement about the axis of the ring the user grabbed.

    A capture's instances stand at whatever angle the game left them at, while a placement's transform and the
    surface it recorded are held in that instance's space. The rings send a world rotation, so it has to be carried
    into that space before it is applied. Applied as if the instance stood square to the stage, it aims the patch
    about some other axis: the ring the user drags tips the grass over, or does nothing at all.
    """

    async def setUp(self):
        await super().setUp()
        # The one thing the shared stage does not have: an instance that does not stand square to the stage.
        UsdGeom.Xform(self.stage.GetPrimAtPath(Sdf.Path(_INSTANCE_ROOT))).AddRotateXYZOp().Set(Gf.Vec3f(90.0, 0.0, 0.0))
        self.parent_world = build_prototype_target(self.stage, Sdf.Path(_PROTOTYPE_ROOT)).parent_world

    def world_up(self, path: str) -> Gf.Vec3d:
        """The direction a placement's own up axis points in the stage, once the instance has had its say."""
        return self.parent_world.TransformDir(_up_of(self.authored(path)[1])).GetNormalized()

    def world_position(self, path: str) -> Gf.Vec3d:
        """Where a placement stands in the stage."""
        return self.parent_world.Transform(Gf.Vec3d(*self.authored(path)[0]))

    async def test_a_ring_aims_every_placement_about_the_world_axis_it_stands_for(self):
        # Arrange
        path = self.grass[0]
        spin = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), 45.0))
        expected = spin.TransformDir(self.world_up(path)).GetNormalized()

        # Act
        self.drag(_yaw(45.0, Gf.Vec3d(0.0, 0.0, 0.0)), self.grass)

        # Assert
        self.assertLess((self.world_up(path) - expected).GetLength(), 1e-6, f"{self.world_up(path)} != {expected}")

    async def test_a_turn_still_leaves_every_placement_standing_where_it_was(self):
        # Arrange
        before = [self.world_position(path) for path in self.grass]

        # Act
        self.drag(_yaw(45.0, Gf.Vec3d(0.0, 0.0, 0.0)), self.grass)

        # Assert
        for was, now in zip(before, [self.world_position(path) for path in self.grass]):
            self.assertLess((now - was).GetLength(), 1e-6, f"{now} != {was}")

    async def test_a_recompose_after_a_conforming_slide_under_the_rotated_instance_gives_back_what_it_left(self):
        # Arrange - the ridge stands at the instance's angle, so world up is not the up axis a recompose stands it on.
        # Lifted off the surface and aligned to a stroke, so the offset and the heading have to follow onto the far face
        settings = _settings(vertical_offset=5.0, align_to_stroke=True)
        self.fold_the_capture_into_a_ridge()
        self.stand_on_the_near_face(self.grass, settings=settings, turn=_RECORDED_TURN, heading=_STROKE_HEADING)
        self.drag(self.across_the_crease(), self.grass, conform=True)
        slid = [self.authored(path) for path in self.grass]

        # Act
        recomposed = self.recompose(self.grass, settings)

        # Assert
        self.assert_on_the_far_face(self.grass)
        self.assert_recomposed_to(recomposed, slid)


class TestTurnHelpers(omni.kit.test.AsyncTestCase):
    """The turn a gizmo drag reports and the turn typed into the Scatter window have to mean the same thing."""

    async def test_a_turn_read_back_from_its_matrix_is_the_turn_that_built_it(self):
        # Arrange
        turn = (12.0, -34.0, 56.0)

        # Act
        read_back = turn_to_degrees(turn_matrix(turn))

        # Assert
        for was, now in zip(turn, read_back):
            self.assertAlmostEqual(was, now, places=6)

    async def test_no_turn_is_the_identity(self):
        # Act
        matrix = turn_matrix((0.0, 0.0, 0.0))

        # Assert
        self.assertEqual(turn_to_degrees(matrix), (0.0, 0.0, 0.0))

    async def test_turning_by_a_turn_and_its_inverse_leaves_nothing_behind(self):
        # Arrange
        turn = turn_matrix((20.0, 40.0, 60.0))

        # Act
        degrees = turn_to_degrees(turn * turn.GetInverse())

        # Assert
        for value in degrees:
            self.assertAlmostEqual(value, 0.0, places=6)


class TestATurnThatSurvivesASettingsChange(_MoveTestCase):
    """A turn is recorded whole, so the aim the user gave a patch is still there after it is recomposed.

    Only the yaw used to be recorded, so a patch tipped over by the rings stood straight back up the next time any
    setting recomposed it, and the tilt the user had dialled in was gone.
    """

    async def test_a_tilt_is_still_there_after_a_settings_change(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        self.drag(_tilt(90.0, pivot), self.grass)
        tipped = [_up_of(self.authored(path)[1]) for path in self.grass]

        # Act
        self.reapply(_settings(), self.grass)

        # Assert
        for was, now in zip(tipped, [_up_of(self.authored(path)[1]) for path in self.grass]):
            self.assertLess((now - was).GetLength(), 1e-4, f"{now} != {was}")

    async def test_a_placement_that_records_no_turn_is_composed_exactly_as_it_always_was(self):
        # Arrange - nothing has turned this patch, so it records no turn, as everything painted before them does
        before = [self.authored(path) for path in self.grass]
        self.assertTrue(all(self.attribute(path, SCATTER_TURN_ATTR) is None for path in self.grass))

        # Act
        self.reapply(_settings(), self.grass)

        # Assert
        self.assertEqual([self.authored(path) for path in self.grass], before)

    async def test_two_turns_in_a_row_add_up_rather_than_replacing_one_another(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))

        # Act
        self.drag(_yaw(30.0, pivot), self.grass)
        self.drag(_yaw(20.0, pivot), self.grass)

        # Assert
        recorded = [self.attribute(path, SCATTER_TURN_ATTR) for path in self.grass]
        self.assertTrue(all(abs(value[2] - 50.0) < 1e-4 for value in recorded), recorded)

    async def test_a_turn_leaves_the_heading_each_placement_recorded_alone(self):
        # Arrange
        self.record_heading(self.grass, _STROKE_HEADING)
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        before = [tuple(self.attribute(path, SCATTER_ORIGIN_ATTR)) for path in self.grass]

        # Act
        self.drag(_yaw(40.0, pivot), self.grass)

        # Assert - the turn is recorded whole, so a heading turned with it would turn the patch twice when recomposed
        self.assertEqual([tuple(self.attribute(path, SCATTER_ORIGIN_ATTR)) for path in self.grass], before)

    async def test_a_recompose_with_align_to_stroke_after_a_turn_gives_back_what_the_turn_left(self):
        # Arrange - recomposed along its heading first, so the patch stands the way the brush would have painted it
        aligned = _settings(align_to_stroke=True)
        self.record_heading(self.grass, _STROKE_HEADING)
        self.reapply(aligned, self.grass)
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        self.drag(_yaw(40.0, pivot), self.grass)
        turned = [self.authored(path) for path in self.grass]

        # Act
        recomposed = self.recompose(self.grass, aligned)

        # Assert
        self.assert_recomposed_to(recomposed, turned)


class TestPreparedMove(_MoveTestCase):
    """A drag reads its patch once and measures every step from there."""

    async def test_apply_after_another_slide_matches_a_fresh_move_by_the_new_slide(self):
        # Arrange
        prepared = prepare_move(self.stage, self.layer, _scope_of(self.grass), self.cache)
        prepared.apply(_translate(80.0, -60.0, 0.0), self.cache)
        _before, expected, expected_outcome = move_scope(
            self.stage, self.layer, _scope_of(self.grass), _translate(30.0, 40.0, 0.0), self.cache
        )

        # Act
        after, outcome = prepared.apply(_translate(30.0, 40.0, 0.0), self.cache)

        # Assert - not carried on from where the step before left it
        self.assertEqual(after, expected)
        self.assertEqual(outcome, expected_outcome)

    async def test_apply_of_a_turn_after_a_slide_matches_a_fresh_move_by_that_turn(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        prepared = prepare_move(self.stage, self.layer, _scope_of(self.grass), self.cache)
        prepared.apply(_translate(80.0, -60.0, 0.0), self.cache)
        _before, expected, expected_outcome = move_scope(
            self.stage, self.layer, _scope_of(self.grass), _tilt(30.0, pivot), self.cache
        )

        # Act
        after, outcome = prepared.apply(_tilt(30.0, pivot), self.cache)

        # Assert
        self.assertEqual(after, expected)
        self.assertEqual(outcome, expected_outcome)

    async def test_sliding_across_a_flat_surface_keeps_every_rotation_bit_identical(self):
        # Arrange - angles a decomposition would hand back in another form, past 180 about Z
        author_placement_transforms(
            self.layer,
            [
                PlacementTransform(
                    prim_path=path,
                    translate=self.authored(path)[0],
                    rotate_xyz=(10.0 + index, -20.0, 250.0 + index),
                    scale=self.authored(path)[2],
                )
                for index, path in enumerate(self.grass)
            ],
        )
        before = [self.authored(path)[1] for path in self.grass]

        # Act
        _start, after, _outcome = move_scope(
            self.stage, self.layer, _scope_of(self.grass), _translate(30.0, 40.0, 0.0), self.cache
        )

        # Assert - the ground faces the same way, so nothing is decomposed and composed again
        self.assertEqual([transform.rotate_xyz for transform in after], before)

    async def test_sliding_a_turned_patch_across_a_flat_surface_keeps_its_recorded_turn_bit_identical(self):
        # Arrange
        pivot = scope_pivot(self.stage, self.layer, _scope_of(self.grass))
        self.drag(_yaw(30.0, pivot), self.grass)
        turns = [tuple(self.attribute(path, SCATTER_TURN_ATTR)) for path in self.grass]
        rotations = [self.authored(path)[1] for path in self.grass]

        # Act
        self.drag(_translate(30.0, 40.0, 0.0), self.grass)

        # Assert
        self.assertEqual([tuple(self.attribute(path, SCATTER_TURN_ATTR)) for path in self.grass], turns)
        self.assertEqual([self.authored(path)[1] for path in self.grass], rotations)


class TestScopeDragSession(_MoveTestCase):
    async def setUp(self):
        await super().setUp()
        self._stack = contextlib.ExitStack()
        usd_context = mock.MagicMock(name="usd_context")
        usd_context.get_stage.return_value = self.stage
        self._stack.enter_context(mock.patch.object(move_module.omni.usd, "get_context", return_value=usd_context))
        self.execute = self._stack.enter_context(mock.patch.object(move_module.omni.kit.commands, "execute"))
        self.brush = mock.Mock(name="controller")
        self.brush.folds_into_preview.return_value = False
        self._stack.enter_context(
            mock.patch.object(move_module, "get_scatter_brush_controller", return_value=self.brush)
        )

    async def tearDown(self):
        self._stack.close()
        await super().tearDown()

    def open_drag(self, soft_limit: int | None = None) -> ScopeDragSession:
        """Open a drag of the grass patch, optionally with a smaller soft limit than the real one."""
        if soft_limit is not None:
            self._stack.enter_context(mock.patch.object(move_module, "LIVE_EDIT_SOFT_LIMIT", soft_limit))
        session = ScopeDragSession("", self.cache)
        self.assertTrue(session.begin(_scope_of(self.grass), conform=True))
        return session

    def offsets_from(self, before: list[tuple]) -> list[tuple[float, float]]:
        """How far each grass placement now stands from where it stood, in the plane of the quad."""
        return [(now[0] - was[0], now[1] - was[1]) for now, was in zip(self.positions(self.grass), before)]

    async def test_update_of_a_patch_over_the_soft_limit_writes_nothing(self):
        # Arrange
        session = self.open_drag(soft_limit=len(self.grass) - 1)
        before = self.positions(self.grass)

        # Act
        session.update(_translate(30.0, 40.0, 0.0))

        # Assert
        self.assertEqual(self.positions(self.grass), before)

    async def test_update_of_a_patch_at_the_soft_limit_moves_it_at_once(self):
        # Arrange
        session = self.open_drag(soft_limit=len(self.grass))
        before = self.positions(self.grass)

        # Act
        session.update(_translate(30.0, 40.0, 0.0))

        # Assert
        for dx, dy in self.offsets_from(before):
            self.assertAlmostEqual(dx, 30.0, places=6)
            self.assertAlmostEqual(dy, 40.0, places=6)

    async def test_commit_of_a_patch_over_the_soft_limit_applies_the_last_delta_it_reached(self):
        # Arrange
        session = self.open_drag(soft_limit=len(self.grass) - 1)
        before = self.positions(self.grass)
        session.update(_translate(80.0, -60.0, 0.0))
        session.update(_translate(30.0, 40.0, 0.0))

        # Act
        session.commit()

        # Assert
        for dx, dy in self.offsets_from(before):
            self.assertAlmostEqual(dx, 30.0, places=6)
            self.assertAlmostEqual(dy, 40.0, places=6)

    async def test_commit_of_a_drag_that_does_not_fold_into_the_preview_executes_one_reapply_command(self):
        # Arrange
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))

        # Act
        session.commit()

        # Assert
        self.execute.assert_called_once()
        self.assertEqual(self.execute.call_args.args[0], "ScatterReapplyCommand")
        self.assertEqual(self.execute.call_args.kwargs["layer_identifier"], self.layer.identifier)

    async def test_commit_of_a_drag_that_folds_into_the_preview_executes_no_command_and_keeps_the_move(self):
        # Arrange
        self.brush.folds_into_preview.return_value = True
        session = self.open_drag()
        before = self.positions(self.grass)
        session.update(_translate(30.0, 40.0, 0.0))

        # Act
        session.commit()

        # Assert
        self.execute.assert_not_called()
        self.brush.folds_into_preview.assert_called_once_with("", self.layer.identifier, _scope_of(self.grass))
        self.assertTrue(all(abs(dx - 30.0) < 1e-6 and abs(dy - 40.0) < 1e-6 for dx, dy in self.offsets_from(before)))

    async def test_commit_after_the_preview_ended_mid_drag_still_folds_the_drag_it_opened_on_the_preview(self):
        # Arrange - undoing the stroke ends its preview while the drag is still open
        self.brush.folds_into_preview.return_value = True
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))
        self.brush.folds_into_preview.return_value = False

        # Act
        session.commit()

        # Assert
        self.execute.assert_not_called()

    async def test_commit_of_a_drag_whose_placements_were_all_removed_executes_no_command(self):
        # Arrange
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))
        remove_placements(self.layer, self.grass)

        # Act
        session.commit()

        # Assert
        self.execute.assert_not_called()

    async def test_commit_of_a_drag_with_a_removed_placement_commits_only_the_placements_left(self):
        # Arrange
        self.assertGreater(len(self.grass), 1, "the test needs a placement left once one is removed")
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))
        remove_placements(self.layer, self.grass[:1])

        # Act
        session.commit()

        # Assert
        kwargs = self.execute.call_args.kwargs
        self.assertEqual([transform.prim_path for transform in kwargs["after"]], self.grass[1:])
        self.assertEqual([transform.prim_path for transform in kwargs["before"]], self.grass[1:])

    async def test_begin_with_a_drag_still_open_commits_that_drag(self):
        # Arrange - a drag whose end never arrived, because the gizmo was hidden in the middle of it
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))

        # Act
        session.begin(_scope_of(self.grass), conform=True)

        # Assert
        self.execute.assert_called_once()
        self.assertEqual(self.execute.call_args.args[0], "ScatterReapplyCommand")

    async def test_begin_with_a_drag_still_open_ends_the_interaction_of_that_drag(self):
        # Arrange
        self._stack.enter_context(mock.patch.object(move_module, "begin_interaction", side_effect=["first", "second"]))
        end_interaction = self._stack.enter_context(mock.patch.object(move_module, "end_interaction"))
        session = self.open_drag()

        # Act
        session.begin(_scope_of(self.grass), conform=True)

        # Assert
        end_interaction.assert_called_once_with("first")
        self.assertTrue(session.active)

    async def test_commit_when_writing_the_last_step_raises_still_ends_the_interaction(self):
        # Arrange
        end_interaction = self._stack.enter_context(
            mock.patch.object(move_module, "end_interaction", wraps=move_module.end_interaction)
        )
        session = self.open_drag(soft_limit=len(self.grass) - 1)
        session.update(_translate(30.0, 40.0, 0.0))
        self._stack.enter_context(
            mock.patch.object(move_module, "author_placement_transforms", side_effect=RuntimeError("write failed"))
        )

        # Act
        with self.assertRaises(RuntimeError):
            session.commit()

        # Assert
        end_interaction.assert_called_once()
        self.assertFalse(session.active)

    async def test_cancel_when_writing_the_start_back_raises_still_ends_the_interaction(self):
        # Arrange
        end_interaction = self._stack.enter_context(
            mock.patch.object(move_module, "end_interaction", wraps=move_module.end_interaction)
        )
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))
        self._stack.enter_context(
            mock.patch.object(move_module, "author_placement_transforms", side_effect=RuntimeError("write failed"))
        )

        # Act
        with self.assertRaises(RuntimeError):
            session.cancel()

        # Assert
        end_interaction.assert_called_once()
        self.assertFalse(session.active)

    async def test_cancel_of_a_drag_on_a_placement_that_recorded_no_surface_leaves_it_recording_none(self):
        # Arrange - painted before the brush recorded surfaces; the drag records one for it at every step
        legacy = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(legacy))
        spec.RemoveProperty(spec.attributes[SCATTER_ORIGIN_ATTR])
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))

        # Act
        session.cancel()

        # Assert
        self.assertIsNone(self.attribute(legacy, SCATTER_ORIGIN_ATTR))

    async def test_commit_of_a_drag_on_a_placement_without_a_surface_tells_the_undo_to_remove_its_new_one(self):
        # Arrange
        legacy = self.grass[0]
        spec = self.layer.GetPrimAtPath(Sdf.Path(legacy))
        spec.RemoveProperty(spec.attributes[SCATTER_ORIGIN_ATTR])
        session = self.open_drag()
        session.update(_translate(30.0, 40.0, 0.0))

        # Act
        session.commit()

        # Assert
        self.assertEqual(self.execute.call_args.kwargs["unrecorded_origins"], [legacy])
