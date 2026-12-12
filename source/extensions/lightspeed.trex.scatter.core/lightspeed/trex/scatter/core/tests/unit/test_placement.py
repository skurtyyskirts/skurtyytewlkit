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

import dataclasses
import json
import math
import os
import pathlib
import tempfile
from unittest.mock import patch

import numpy as np
import omni.kit.test
from lightspeed.common.constants import IS_REMIX_REF_ATTR
from lightspeed.trex.scatter.core import placement as placement_module
from lightspeed.trex.scatter.core.constants import (
    CONTAINER_PREFIX,
    IS_REMIX_SCATTER_ATTR,
    PLACEMENT_PREFIX,
    SCATTER_ASSET_ATTR,
    SCATTER_BRUSH_ID_ATTR,
    SCATTER_KEY_ATTR,
    SCATTER_ORIGIN_ATTR,
    SCATTER_TRANSFORM_KEY_ATTR,
)
from lightspeed.trex.scatter.core.geometry import MeshSurfaceCache, SurfaceSample
from lightspeed.trex.scatter.core.placement import (
    PlacementPool,
    PlacementRecord,
    SceneScatterCost,
    author_placements,
    container_path_for,
    erase_candidates,
    existing_placement_points,
    flood_sample_count,
    generate_flood,
    generate_stamp,
    make_relative_asset_path,
    new_placement_name,
    placement_pool,
    prune_inert_overs,
    remove_placements,
    restore_prims,
    scene_scatter_cost,
    snapshot_prims,
    to_world_points,
    transform_key,
)
from lightspeed.trex.scatter.core.sampling import PaddingIndex
from lightspeed.trex.scatter.core.settings import (
    EraseScope,
    Falloff,
    ScaleMode,
    ScatterAssetEntry,
    ScatterBrushSettings,
    UpAxis,
)
from lightspeed.trex.scatter.core.targets import ScatterTarget, reset_instance_index
from pxr import Gf, Sdf, Usd, UsdGeom

_PROTOTYPE_ROOT = "/RootNode/meshes/mesh_0123456789ABCDEF"
_INSTANCE_ROOT = "/RootNode/instances/inst_0123456789ABCDEF_0"
_MESH_PATH = f"{_INSTANCE_ROOT}/mesh"
_CONTAINER_PATH = f"{_PROTOTYPE_ROOT}/{CONTAINER_PREFIX}default"
_OTHER_PROTOTYPE_ROOT = "/RootNode/meshes/mesh_FEDCBA9876543210"
_OTHER_CONTAINER_PATH = f"{_OTHER_PROTOTYPE_ROOT}/{CONTAINER_PREFIX}default"
_PARENT_OFFSET = Gf.Vec3d(100.0, 0.0, 0.0)
_CENTER_WORLD = np.array([100.0, 0.0, 0.0])
_FLOOR_NORMAL = (0.0, 0.0, 1.0)
_DOWN_NORMAL = (0.0, 0.0, -1.0)
_WALL_NORMAL = (-1.0, 0.0, 0.0)
_HALF_SIZE = 500.0
_XFORM_OP_ORDER = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
_ASSET_USDA = """#usda 1.0
(
    defaultPrim = "Root"
    upAxis = "Z"
)

def Xform "Root"
{
    def Cube "Cube"
    {
    }
}
"""


def _build_flat_quad_scene(stage: Usd.Stage) -> None:
    """Author an instance translated by ``_PARENT_OFFSET`` holding a flat quad in the XY plane, plus the prototype."""
    instance = UsdGeom.Xform.Define(stage, _INSTANCE_ROOT)
    instance.AddTranslateOp().Set(_PARENT_OFFSET)
    mesh = UsdGeom.Mesh.Define(stage, _MESH_PATH)
    mesh.GetPointsAttr().Set(
        [
            (-_HALF_SIZE, -_HALF_SIZE, 0.0),
            (_HALF_SIZE, -_HALF_SIZE, 0.0),
            (_HALF_SIZE, _HALF_SIZE, 0.0),
            (-_HALF_SIZE, _HALF_SIZE, 0.0),
        ]
    )
    mesh.GetFaceVertexCountsAttr().Set([4])
    mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    stage.DefinePrim(_PROTOTYPE_ROOT, "Xform")


def _material_override(encoding: int | None = None) -> dict:
    """One shader override payload of the shape ``build_materials_payload`` produces."""
    return {
        "shader_rel_path": "XForms/Looks/brick/Shader",
        "inputs": {"inputs:diffuse_texture": "./textures/brick.a.rtex.dds"},
        "encoding": encoding,
    }


def _make_record(
    name: str,
    asset_path: str,
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
    container_path: str = _CONTAINER_PATH,
) -> PlacementRecord:
    return PlacementRecord(
        container_path=container_path,
        prim_name=name,
        asset_rel_path=asset_path,
        asset_abs_path=asset_path,
        translate=translate,
        rotate_xyz=(0.0, 0.0, 90.0),
        scale=(2.0, 2.0, 2.0),
        brush_id="Default",
    )


def _center_sample(normal: tuple[float, float, float] = _FLOOR_NORMAL) -> SurfaceSample:
    return SurfaceSample(position=_CENTER_WORLD.copy(), normal=np.array(normal), triangle_index=0, distance=0.0)


class _AngledSurfaceCache:
    """Mesh cache stand-in that leaves every candidate where it is and gives them the given normals in turn.

    It is how a stamp is made to straddle the edge of a floor: the candidates alternate between the floor and the
    wall beside it, exactly as projecting a disk past that edge would leave them.
    """

    def __init__(self, normals: list[tuple[float, float, float]]):
        self._normals = normals

    def closest_points(self, _mesh_path, candidates, _max_distance):
        count = len(candidates)
        normals = np.array([self._normals[index % len(self._normals)] for index in range(count)], dtype=np.float64)
        return np.asarray(candidates, dtype=np.float64), normals.reshape(count, 3), np.ones(count, dtype=bool)


def _recorded_normal(record: PlacementRecord) -> tuple[float, float, float]:
    """The parent-space surface normal a record was composed from."""
    return tuple(round(value, 9) for value in record.origin[3:6])


class TestPlacementRecord(omni.kit.test.AsyncTestCase):
    async def test_from_dict_of_to_dict_round_trips_every_field(self):
        # Arrange
        record = _make_record("s_0123456789ab", "C:/assets/cube.usda", translate=(1.5, -2.0, 3.25))

        # Act
        restored = PlacementRecord.from_dict(record.to_dict())

        # Assert
        self.assertEqual(restored, record)
        self.assertIsInstance(restored.translate, tuple)
        self.assertIsInstance(restored.rotate_xyz, tuple)
        self.assertIsInstance(restored.scale, tuple)

    async def test_to_dict_is_json_serializable_with_list_vectors(self):
        # Arrange
        record = _make_record("s_0123456789ab", "C:/assets/cube.usda", translate=(1.0, 2.0, 3.0))

        # Act
        payload = json.loads(json.dumps(record.to_dict()))

        # Assert
        self.assertEqual(payload["container_path"], _CONTAINER_PATH)
        self.assertEqual(payload["prim_name"], "s_0123456789ab")
        self.assertEqual(payload["asset_rel_path"], "C:/assets/cube.usda")
        self.assertEqual(payload["asset_abs_path"], "C:/assets/cube.usda")
        self.assertEqual(payload["translate"], [1.0, 2.0, 3.0])
        self.assertEqual(payload["rotate_xyz"], [0.0, 0.0, 90.0])
        self.assertEqual(payload["scale"], [2.0, 2.0, 2.0])
        self.assertEqual(payload["brush_id"], "Default")

    async def test_prim_path_joins_container_path_and_prim_name(self):
        # Arrange
        record = _make_record("s_0123456789ab", "C:/assets/cube.usda")

        # Act
        prim_path = record.prim_path

        # Assert
        self.assertEqual(prim_path, f"{_CONTAINER_PATH}/s_0123456789ab")


class TestPlacementFunctions(omni.kit.test.AsyncTestCase):
    async def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self._asset_a = self._write_asset("cube_a.usda")
        self._asset_b = self._write_asset("cube_b.usda")
        self._stage = Usd.Stage.CreateInMemory()
        self._layer = self._stage.GetRootLayer()
        _build_flat_quad_scene(self._stage)
        self._cache = MeshSurfaceCache(lambda: self._stage)
        instance_prim = self._stage.GetPrimAtPath(_INSTANCE_ROOT)
        self._target = ScatterTarget(
            prototype_root=Sdf.Path(_PROTOTYPE_ROOT),
            parent_instance_root=Sdf.Path(_INSTANCE_ROOT),
            mesh_path=Sdf.Path(_MESH_PATH),
            parent_world=UsdGeom.Xformable(instance_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()),
            instance_count=1,
        )
        self._settings = ScatterBrushSettings(
            radius=50.0, density=8.0, strength=1.0, padding=0.0, falloff=Falloff.CONSTANT, vertical_offset=0.0
        )
        self._assets = [ScatterAssetEntry(path=self._asset_a, up_axis=UpAxis.Z)]

    async def tearDown(self):
        self._cache.destroy()
        self._cache = None
        self._stage = None
        self._layer = None
        self._temp_dir.cleanup()

    def _write_asset(self, file_name: str) -> str:
        path = pathlib.Path(self._temp_dir.name) / "assets" / file_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_ASSET_USDA, encoding="utf-8")
        return path.as_posix()

    def _author(self, *records: PlacementRecord) -> list[str]:
        return author_placements(self._layer, list(records))

    def _stamp(
        self,
        settings: ScatterBrushSettings | None = None,
        assets: list[ScatterAssetEntry] | None = None,
        padding_index: PaddingIndex | None = None,
        seed: int = 1234,
        stage_meters_per_unit: float = 1.0,
        cache=None,
        center: SurfaceSample | None = None,
        view_point: Gf.Vec3d | None = None,
    ) -> list[PlacementRecord]:
        return generate_stamp(
            self._cache if cache is None else cache,
            self._target,
            _center_sample() if center is None else center,
            self._settings if settings is None else settings,
            self._assets if assets is None else assets,
            np.random.default_rng(seed),
            PaddingIndex(1.0) if padding_index is None else padding_index,
            None,
            UpAxis.Z,
            stage_meters_per_unit,
            self._layer,
            view_point=view_point,
        )

    def _flood(
        self,
        max_count: int,
        settings: ScatterBrushSettings | None = None,
        stage_meters_per_unit: float = 1.0,
    ) -> list[PlacementRecord]:
        return generate_flood(
            self._cache,
            self._target,
            self._settings if settings is None else settings,
            self._assets,
            np.random.default_rng(42),
            PaddingIndex(1.0),
            UpAxis.Z,
            stage_meters_per_unit,
            self._layer,
            max_count,
        )

    def _world_translate(self, record: PlacementRecord) -> Gf.Vec3d:
        return self._target.parent_world.Transform(Gf.Vec3d(*record.translate))

    def _add_wall_to_quad(self) -> None:
        """Stand a wall as large as the floor quad up along its +X edge, in the same mesh."""
        mesh = UsdGeom.Mesh(self._stage.GetPrimAtPath(_MESH_PATH))
        floor = [(-_HALF_SIZE, -_HALF_SIZE, 0.0), (_HALF_SIZE, -_HALF_SIZE, 0.0), (_HALF_SIZE, _HALF_SIZE, 0.0)]
        floor.append((-_HALF_SIZE, _HALF_SIZE, 0.0))
        wall = [(_HALF_SIZE, -_HALF_SIZE, 0.0), (_HALF_SIZE, _HALF_SIZE, 0.0)]
        wall += [(_HALF_SIZE, _HALF_SIZE, 2.0 * _HALF_SIZE), (_HALF_SIZE, -_HALF_SIZE, 2.0 * _HALF_SIZE)]
        mesh.GetPointsAttr().Set([*floor, *wall])
        mesh.GetFaceVertexCountsAttr().Set([4, 4])
        mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3, 4, 5, 6, 7])

    async def test_container_path_for_appends_prefixed_slug_to_prototype(self):
        # Arrange
        prototype_root = Sdf.Path(_PROTOTYPE_ROOT)

        # Act
        container_path = container_path_for(prototype_root, "mossy_rocks")

        # Assert
        self.assertEqual(container_path, Sdf.Path(f"{_PROTOTYPE_ROOT}/{CONTAINER_PREFIX}mossy_rocks"))

    async def test_container_path_for_accepts_string_prototype(self):
        # Arrange
        prototype_root = _PROTOTYPE_ROOT

        # Act
        container_path = container_path_for(prototype_root, "default")

        # Assert
        self.assertEqual(container_path, Sdf.Path(_CONTAINER_PATH))

    async def test_make_relative_asset_path_on_disk_layer_returns_relative_forward_slash_path(self):
        # Arrange
        project_dir = pathlib.Path(self._temp_dir.name) / "project"
        project_dir.mkdir(parents=True, exist_ok=True)
        layer = Sdf.Layer.CreateNew((project_dir / "mod.usda").as_posix())
        asset_abs_path = (project_dir / "assets" / "cube.usda").as_posix()

        # Act
        relative_path = make_relative_asset_path(layer, asset_abs_path)

        # Assert
        self.assertIn(relative_path, ("./assets/cube.usda", "assets/cube.usda"))
        self.assertNotIn("\\", relative_path)
        self.assertFalse(os.path.isabs(relative_path))
        self.assertEqual(
            os.path.normcase(os.path.normpath(layer.ComputeAbsolutePath(relative_path))),
            os.path.normcase(os.path.normpath(asset_abs_path)),
        )

    async def test_make_relative_asset_path_anonymous_layer_returns_absolute_forward_slash_path(self):
        # Arrange
        layer = Sdf.Layer.CreateAnonymous()
        asset_abs_path = "C:\\projects\\assets\\cube.usda"

        # Act
        relative_path = make_relative_asset_path(layer, asset_abs_path)

        # Assert
        self.assertEqual(relative_path, "C:/projects/assets/cube.usda")

    async def test_new_placement_name_has_prefix_and_twelve_hex_characters(self):
        # Arrange
        expected_length = len(PLACEMENT_PREFIX) + 12

        # Act
        name = new_placement_name()

        # Assert
        self.assertTrue(name.startswith(PLACEMENT_PREFIX))
        self.assertEqual(len(name), expected_length)
        self.assertTrue(all(character in "0123456789abcdef" for character in name[len(PLACEMENT_PREFIX) :]))
        self.assertTrue(Sdf.Path.IsValidIdentifier(name))

    async def test_existing_placement_points_composes_local_translate_with_parent_world(self):
        # Arrange
        self._author(
            _make_record("s_000000000001", self._asset_a, translate=(0.0, 0.0, 0.0)),
            _make_record("s_000000000002", self._asset_a, translate=(10.0, 20.0, 30.0)),
        )
        # A plain child without the scatter markers must not count as a placement.
        UsdGeom.Xform.Define(self._stage, f"{_CONTAINER_PATH}/helper")

        # Act
        points = existing_placement_points(self._stage, self._target)

        # Assert
        self.assertEqual(points.shape, (2, 3))
        np.testing.assert_allclose(points[np.argsort(points[:, 0])], [[100.0, 0.0, 0.0], [110.0, 20.0, 30.0]])

    async def test_scene_scatter_cost_counts_every_placement_once_per_instance_of_its_prototype(self):
        # Arrange - two placements on a prototype with two instances, one on a prototype with none
        self.addCleanup(reset_instance_index)
        UsdGeom.Xform.Define(self._stage, "/RootNode/instances/inst_0123456789ABCDEF_1")
        self._stage.DefinePrim(_OTHER_PROTOTYPE_ROOT, "Xform")
        self._author(
            _make_record("s_000000000001", self._asset_a),
            _make_record("s_000000000002", self._asset_a),
            _make_record("s_000000000003", self._asset_a, container_path=_OTHER_CONTAINER_PATH),
        )
        # A plain child without the placement name must not count as a placement.
        UsdGeom.Xform.Define(self._stage, f"{_CONTAINER_PATH}/helper")

        # Act
        cost = scene_scatter_cost(self._stage)

        # Assert
        self.assertEqual(cost, SceneScatterCost(placements=3, rendered_prims=2 * 2 + 1, prototypes=2))

    async def test_scene_scatter_cost_without_a_capture_returns_zero(self):
        # Arrange
        stage = Usd.Stage.CreateInMemory()

        # Act
        cost = scene_scatter_cost(stage)

        # Assert
        self.assertEqual(cost, SceneScatterCost())

    async def test_existing_placement_points_without_container_returns_empty_array(self):
        # Arrange
        target = self._target

        # Act
        points = existing_placement_points(self._stage, target)

        # Assert
        self.assertEqual(points.shape, (0, 3))

    async def test_existing_placement_points_of_a_raised_placement_returns_the_surface_point_it_recorded(self):
        # Arrange - a placement lifted 500 off the floor by a vertical offset, standing on the point it recorded
        raised = dataclasses.replace(
            _make_record("s_000000000001", self._asset_a, translate=(10.0, 20.0, 500.0)),
            origin=(10.0, 20.0, 0.0, 0.0, 0.0, 1.0),
        )
        self._author(raised)

        # Act
        points = existing_placement_points(self._stage, self._target)

        # Assert
        np.testing.assert_allclose(points, [[110.0, 20.0, 0.0]])

    async def test_placement_pool_take_within_reaches_a_raised_placement_from_the_surface_under_it(self):
        # Arrange - the brush sits on the floor under a placement raised by more than its radius
        raised = dataclasses.replace(
            _make_record("s_000000000001", self._asset_a, translate=(10.0, 20.0, 500.0)),
            origin=(10.0, 20.0, 0.0, 0.0, 0.0, 1.0),
        )
        self._author(raised)
        pool = placement_pool(self._stage, self._target)

        # Act
        taken = pool.take_within(Gf.Vec3d(110.0, 20.0, 0.0), 5.0)

        # Assert
        self.assertEqual(taken, [Sdf.Path(raised.prim_path)])

    async def test_to_world_points_applies_the_parent_transform_to_every_point(self):
        # Arrange
        parent_world = Gf.Matrix4d().SetScale(Gf.Vec3d(2.0, 2.0, 2.0)) * Gf.Matrix4d().SetTranslate(_PARENT_OFFSET)
        points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])

        # Act
        world = to_world_points(points, parent_world)

        # Assert
        np.testing.assert_allclose(world, [[100.0, 0.0, 0.0], [102.0, 4.0, 6.0]])

    async def test_flood_sample_count_scales_the_density_from_the_brush_disk_to_the_mesh_area(self):
        # Arrange - the quad is 1000 x 1000, and a brush of radius 50 covers pi * 50 * 50 of it
        settings = self._settings.model_copy(update={"density": 2.0, "radius": 50.0})
        expected = math.ceil(2.0 * 1000.0 * 1000.0 / (math.pi * 50.0 * 50.0))

        # Act
        count = flood_sample_count(self._cache, self._target, settings)

        # Assert
        self.assertEqual(count, expected)

    async def test_flood_sample_count_of_a_mesh_that_is_not_there_returns_zero(self):
        # Arrange
        target = dataclasses.replace(self._target, mesh_path=Sdf.Path(f"{_INSTANCE_ROOT}/missing"))

        # Act
        count = flood_sample_count(self._cache, target, self._settings)

        # Assert
        self.assertEqual(count, 0)

    async def test_generate_stamp_density_eight_yields_eight_records(self):
        # Arrange
        padding_index = PaddingIndex(1.0)

        # Act
        records = self._stamp(padding_index=padding_index)

        # Assert
        self.assertEqual(len(records), 8)

    async def test_generate_stamp_density_one_half_places_one_candidate_on_about_half_the_stamps(self):
        # Arrange
        settings = self._settings.model_copy(update={"density": 0.5})
        stamp_count = 400

        # Act
        counts = [len(self._stamp(settings=settings, seed=seed)) for seed in range(stamp_count)]

        # Assert - never more than the one candidate, and close to one stamp in two (within five standard deviations)
        self.assertEqual(set(counts), {0, 1})
        self.assertAlmostEqual(sum(counts), stamp_count / 2, delta=50)

    async def test_generate_stamp_density_two_and_a_half_places_two_or_three_candidates(self):
        # Arrange
        settings = self._settings.model_copy(update={"density": 2.5})

        # Act
        counts = {len(self._stamp(settings=settings, seed=seed)) for seed in range(60)}

        # Assert
        self.assertEqual(counts, {2, 3})

    async def test_generate_stamp_with_padding_records_every_placement_in_the_padding_index(self):
        # Arrange
        settings = self._settings.model_copy(update={"padding": 1e-6})
        padding_index = PaddingIndex(1.0)

        # Act
        records = self._stamp(settings=settings, padding_index=padding_index)

        # Assert
        self.assertEqual(len(padding_index), len(records))

    async def test_generate_stamp_without_padding_leaves_the_padding_index_empty(self):
        # Arrange
        settings = self._settings.model_copy(update={"padding": 0.0})
        padding_index = PaddingIndex(1.0)

        # Act
        self._stamp(settings=settings, padding_index=padding_index)

        # Assert
        self.assertEqual(len(padding_index), 0)

    async def test_generate_stamp_strength_zero_yields_no_records(self):
        # Arrange
        settings = self._settings.model_copy(update={"strength": 0.0})

        # Act
        records = self._stamp(settings=settings)

        # Assert
        self.assertEqual(records, [])

    async def test_generate_stamp_padding_skips_points_near_existing_placements(self):
        # Arrange
        settings = self._settings.model_copy(update={"padding": 200.0})
        padding_index = PaddingIndex(200.0)
        padding_index.add(_CENTER_WORLD)

        # Act
        records = self._stamp(settings=settings, padding_index=padding_index)

        # Assert
        self.assertEqual(records, [])
        self.assertEqual(len(padding_index), 1)

    async def test_generate_stamp_records_target_container_and_relative_asset_path(self):
        # Arrange
        expected_container = str(container_path_for(self._target.prototype_root, self._settings.slug()))
        expected_asset = make_relative_asset_path(self._layer, self._asset_a)

        # Act
        records = self._stamp(seed=7)

        # Assert
        self.assertEqual(len(records), 8)
        self.assertEqual({record.container_path for record in records}, {expected_container})
        self.assertEqual({record.asset_rel_path for record in records}, {expected_asset})
        self.assertEqual({record.asset_abs_path for record in records}, {self._asset_a})
        self.assertEqual({record.brush_id for record in records}, {self._settings.preset_name})
        self.assertEqual(len({record.prim_name for record in records}), 8)
        self.assertTrue(all(record.prim_name.startswith(PLACEMENT_PREFIX) for record in records))

    async def test_generate_stamp_transforms_are_in_parent_space(self):
        # Arrange
        center = Gf.Vec3d(*_CENTER_WORLD)

        # Act
        records = self._stamp(seed=99)

        # Assert
        self.assertEqual(len(records), 8)
        for record in records:
            world = self._world_translate(record)
            self.assertLessEqual((world - center).GetLength(), self._settings.radius + 1e-3)
            self.assertAlmostEqual(world[2], 0.0, places=3)
            self.assertAlmostEqual(record.translate[0] + _PARENT_OFFSET[0], world[0], places=6)

    async def test_generate_stamp_in_absolute_size_mode_authors_the_requested_world_height(self):
        # Arrange - a 20 unit tall asset asked to come in at 5 units needs a scale of 0.25.
        settings = ScatterBrushSettings(
            radius=50.0,
            density=8.0,
            strength=1.0,
            padding=0.0,
            falloff=Falloff.CONSTANT,
            vertical_offset=0.0,
            scale_mode=ScaleMode.ABSOLUTE_SIZE,
            scale_enabled=False,
            size_min=5.0,
        )
        assets = [ScatterAssetEntry(path=self._asset_a, up_axis=UpAxis.Z, natural_extent=(3.0, 3.0, 20.0))]

        # Act
        records = self._stamp(settings=settings, assets=assets)

        # Assert
        self.assertTrue(records)
        for record in records:
            for component in record.scale:
                self.assertAlmostEqual(component, 0.25, places=6)

    async def test_generate_stamp_in_absolute_size_mode_measures_along_the_assets_own_up_axis(self):
        # Arrange - a Y-up asset is 20 tall along Y, so that is the extent the height has to be divided by.
        settings = ScatterBrushSettings(
            radius=50.0,
            density=8.0,
            strength=1.0,
            padding=0.0,
            falloff=Falloff.CONSTANT,
            vertical_offset=0.0,
            scale_mode=ScaleMode.ABSOLUTE_SIZE,
            scale_enabled=False,
            size_min=5.0,
        )
        assets = [ScatterAssetEntry(path=self._asset_a, up_axis=UpAxis.Y, natural_extent=(3.0, 20.0, 3.0))]

        # Act
        records = self._stamp(settings=settings, assets=assets)

        # Assert
        self.assertTrue(records)
        for record in records:
            for component in record.scale:
                self.assertAlmostEqual(component, 0.25, places=6)

    async def test_generate_stamp_in_absolute_size_mode_converts_the_assets_unit_scale(self):
        # Arrange - 20 asset units at 0.01 m per unit is 0.2 m, which is 0.2 stage units at 1 m per unit.
        settings = ScatterBrushSettings(
            radius=50.0,
            density=8.0,
            strength=1.0,
            padding=0.0,
            falloff=Falloff.CONSTANT,
            vertical_offset=0.0,
            scale_mode=ScaleMode.ABSOLUTE_SIZE,
            scale_enabled=False,
            size_min=5.0,
        )
        assets = [
            ScatterAssetEntry(
                path=self._asset_a, up_axis=UpAxis.Z, natural_extent=(3.0, 3.0, 20.0), meters_per_unit=0.01
            )
        ]

        # Act
        records = self._stamp(settings=settings, assets=assets, stage_meters_per_unit=1.0)

        # Assert
        self.assertTrue(records)
        for record in records:
            for component in record.scale:
                self.assertAlmostEqual(component, 25.0, places=4)

    async def test_generate_stamp_in_absolute_size_mode_with_unmeasured_asset_authors_the_assets_own_size(self):
        # Arrange - the sampled 5 is a height, so authoring it as a multiplier would place the asset five times over.
        settings = ScatterBrushSettings(
            radius=50.0,
            density=8.0,
            strength=1.0,
            padding=0.0,
            falloff=Falloff.CONSTANT,
            vertical_offset=0.0,
            scale_mode=ScaleMode.ABSOLUTE_SIZE,
            scale_enabled=False,
            size_min=5.0,
        )
        assets = [ScatterAssetEntry(path=self._asset_a, up_axis=UpAxis.Z)]

        # Act
        records = self._stamp(settings=settings, assets=assets)

        # Assert
        self.assertTrue(records)
        for record in records:
            for component in record.scale:
                self.assertAlmostEqual(component, 1.0, places=6)

    async def test_generate_stamp_under_a_scaled_instance_divides_the_scale_by_the_instance_scale(self):
        # Arrange
        settings = ScatterBrushSettings(
            radius=50.0,
            density=8.0,
            strength=1.0,
            padding=0.0,
            falloff=Falloff.CONSTANT,
            vertical_offset=0.0,
            scale_mode=ScaleMode.MULTIPLIER,
            scale_enabled=True,
            scale_min=2.0,
            scale_max=2.0,
        )
        scaled_target = ScatterTarget(
            prototype_root=self._target.prototype_root,
            parent_instance_root=self._target.parent_instance_root,
            mesh_path=self._target.mesh_path,
            parent_world=self._target.parent_world * Gf.Matrix4d().SetScale(Gf.Vec3d(4.0, 4.0, 4.0)),
            instance_count=1,
        )
        original_target, self._target = self._target, scaled_target

        # Act
        try:
            records = self._stamp(settings=settings)
        finally:
            self._target = original_target

        # Assert - 2 divided by the instance's 4, so the placement is still 2 across in world space
        self.assertTrue(records)
        for record in records:
            for component in record.scale:
                self.assertAlmostEqual(component, 0.5, places=6)

    async def test_generate_stamp_without_enabled_assets_returns_no_records(self):
        # Arrange
        assets = [ScatterAssetEntry(path=self._asset_a, enabled=False)]
        padding_index = PaddingIndex(1.0)

        # Act
        records = self._stamp(assets=assets, padding_index=padding_index)

        # Assert
        self.assertEqual(records, [])
        self.assertEqual(len(padding_index), 0)

    async def test_generate_stamp_skips_candidates_steeper_than_max_surface_angle_from_the_stage_up_axis(self):
        # Arrange
        cache = _AngledSurfaceCache([_FLOOR_NORMAL, _WALL_NORMAL])
        settings = self._settings.model_copy(update={"max_surface_angle": 45.0})

        # Act
        records = self._stamp(settings=settings, cache=cache)

        # Assert - every other candidate snapped onto the wall, and only those were skipped
        self.assertEqual([_recorded_normal(record) for record in records], [_FLOOR_NORMAL] * 4)

    async def test_generate_stamp_with_max_surface_angle_180_keeps_every_candidate(self):
        # Arrange
        cache = _AngledSurfaceCache([_FLOOR_NORMAL, _WALL_NORMAL])
        settings = self._settings.model_copy(update={"max_surface_angle": 180.0})

        # Act
        records = self._stamp(settings=settings, cache=cache)

        # Assert
        self.assertEqual(len(records), 8)

    async def test_generate_stamp_with_its_centre_on_a_wall_still_skips_the_wall(self):
        # Arrange - the cursor landed on the wall beside the floor, as it does on a bevel or a ledge
        cache = _AngledSurfaceCache([_FLOOR_NORMAL, _WALL_NORMAL])
        settings = self._settings.model_copy(update={"max_surface_angle": 45.0})

        # Act
        records = self._stamp(settings=settings, cache=cache, center=_center_sample(_WALL_NORMAL))

        # Assert - measured from the stage up axis, only what landed on the floor is kept
        self.assertEqual([_recorded_normal(record) for record in records], [_FLOOR_NORMAL] * 4)

    async def test_generate_stamp_keeps_a_candidate_exactly_at_max_surface_angle(self):
        # Arrange
        sloped = (math.sqrt(0.5), 0.0, math.sqrt(0.5))
        cache = _AngledSurfaceCache([sloped])
        settings = self._settings.model_copy(update={"max_surface_angle": 45.0})

        # Act
        records = self._stamp(settings=settings, cache=cache)

        # Assert
        self.assertEqual(len(records), 8)

    async def test_generate_stamp_keeps_a_perpendicular_candidate_at_a_ninety_degree_limit(self):
        # Arrange - cos(90 degrees) is not exactly zero, so this is where rounding would drop the wall
        cache = _AngledSurfaceCache([(1.0, 0.0, 0.0)])
        settings = self._settings.model_copy(update={"max_surface_angle": 90.0})

        # Act
        records = self._stamp(settings=settings, cache=cache)

        # Assert
        self.assertEqual(len(records), 8)

    async def test_generate_flood_skips_samples_steeper_than_max_surface_angle_from_the_stage_up_axis(self):
        # Arrange
        self._add_wall_to_quad()
        settings = self._settings.model_copy(update={"max_surface_angle": 45.0})

        # Act
        records = self._flood(200, settings=settings)

        # Assert - a flood has no brush centre, so the wall is measured from +Z and dropped
        self.assertGreater(len(records), 0)
        self.assertEqual({_recorded_normal(record) for record in records}, {_FLOOR_NORMAL})

    async def test_generate_flood_with_max_surface_angle_180_keeps_samples_on_the_wall(self):
        # Arrange
        self._add_wall_to_quad()
        settings = self._settings.model_copy(update={"max_surface_angle": 180.0})

        # Act
        records = self._flood(200, settings=settings)

        # Assert
        self.assertTrue(any(abs(record.origin[5]) < 1e-9 for record in records))

    async def test_generate_stamp_on_a_floor_wound_upside_down_records_normals_facing_the_viewer(self):
        # A captured floor is often wound the other way round, so its normals point down into the ground; standing
        # assets on them would hang every one of them upside down under the floor.
        # Arrange
        cache = _AngledSurfaceCache([_DOWN_NORMAL])
        above = Gf.Vec3d(100.0, 0.0, 500.0)

        # Act
        records = self._stamp(cache=cache, center=_center_sample(_DOWN_NORMAL), view_point=above)

        # Assert
        self.assertEqual([_recorded_normal(record) for record in records], [_FLOOR_NORMAL] * 8)

    async def test_generate_stamp_on_a_ceiling_seen_from_below_records_normals_facing_down(self):
        # Arrange
        cache = _AngledSurfaceCache([_FLOOR_NORMAL])
        below = Gf.Vec3d(100.0, 0.0, -500.0)

        # Act
        records = self._stamp(cache=cache, center=_center_sample(_FLOOR_NORMAL), view_point=below)

        # Assert
        self.assertEqual([_recorded_normal(record) for record in records], [_DOWN_NORMAL] * 8)

    async def test_generate_stamp_without_a_view_point_turns_a_downward_floor_up(self):
        # Arrange
        cache = _AngledSurfaceCache([_DOWN_NORMAL])

        # Act
        records = self._stamp(cache=cache, center=_center_sample(_DOWN_NORMAL))

        # Assert
        self.assertEqual([_recorded_normal(record) for record in records], [_FLOOR_NORMAL] * 8)

    async def test_generate_stamp_on_a_floor_wound_upside_down_passes_a_45_degree_max_surface_angle(self):
        # Arrange
        cache = _AngledSurfaceCache([_DOWN_NORMAL])
        settings = self._settings.model_copy(update={"max_surface_angle": 45.0})

        # Act
        records = self._stamp(
            settings=settings, cache=cache, center=_center_sample(_DOWN_NORMAL), view_point=Gf.Vec3d(100, 0, 500)
        )

        # Assert
        self.assertEqual(len(records), 8)

    async def test_generate_flood_on_a_floor_wound_upside_down_records_normals_facing_up(self):
        # Arrange
        UsdGeom.Mesh(self._stage.GetPrimAtPath(_MESH_PATH)).GetFaceVertexIndicesAttr().Set([0, 3, 2, 1])

        # Act
        records = self._flood(20)

        # Assert
        self.assertEqual({_recorded_normal(record) for record in records}, {_FLOOR_NORMAL})

    async def test_generate_flood_caps_at_max_count_and_stays_within_mesh_bbox(self):
        # Arrange
        geometry = self._cache.get(self._target.mesh_path)

        # Act
        records = self._flood(20)

        # Assert
        self.assertEqual(len(records), 20)
        for record in records:
            world = np.array(self._world_translate(record))
            self.assertTrue(np.all(world >= geometry.bbox_min - 1e-3), msg=f"{world} below {geometry.bbox_min}")
            self.assertTrue(np.all(world <= geometry.bbox_max + 1e-3), msg=f"{world} above {geometry.bbox_max}")

    async def test_generate_flood_told_how_many_records_to_keep_returns_the_first_of_those_it_would_draw(self):
        # Arrange - a flood held back by a prim limit draws more samples than it keeps, since some are rejected
        every_record = self._flood(20)

        # Act
        kept = generate_flood(
            self._cache,
            self._target,
            self._settings,
            self._assets,
            np.random.default_rng(42),
            PaddingIndex(1.0),
            UpAxis.Z,
            1.0,
            self._layer,
            20,
            max_records=7,
        )

        # Assert - exactly the head of the whole draw, so stopping early changes nothing but the work done
        self.assertEqual(len(kept), 7)
        self.assertEqual(
            [(record.translate, record.rotate_xyz, record.scale, record.key) for record in kept],
            [(record.translate, record.rotate_xyz, record.scale, record.key) for record in every_record[:7]],
        )

    async def test_generate_flood_large_radius_yields_single_record(self):
        # Arrange
        settings = self._settings.model_copy(update={"radius": 10000.0})

        # Act
        records = self._flood(300, settings=settings)

        # Assert
        self.assertEqual(len(records), 1)

    async def test_generate_flood_zero_max_count_yields_no_records(self):
        # Arrange
        max_count = 0

        # Act
        records = self._flood(max_count)

        # Assert
        self.assertEqual(records, [])

    async def test_erase_candidates_returns_only_marker_prims_within_radius(self):
        # Arrange
        near = _make_record("s_00000000near", self._asset_a, translate=(0.0, 0.0, 0.0))
        far = _make_record("s_000000000far", self._asset_a, translate=(300.0, 0.0, 0.0))
        self._author(near, far)
        UsdGeom.Xform.Define(self._stage, f"{_CONTAINER_PATH}/helper")

        # Act
        candidates = erase_candidates(
            self._stage, self._target, Gf.Vec3d(*_CENTER_WORLD), 50.0, EraseScope.ALL_SCATTERED, []
        )

        # Assert
        self.assertEqual(candidates, [Sdf.Path(near.prim_path)])

    async def test_erase_candidates_brush_assets_scope_filters_by_asset(self):
        # Arrange
        with_a = _make_record("s_0000000000aa", self._asset_a)
        with_b = _make_record("s_0000000000bb", self._asset_b)
        self._author(with_a, with_b)

        # Act
        candidates = erase_candidates(
            self._stage, self._target, Gf.Vec3d(*_CENTER_WORLD), 50.0, EraseScope.BRUSH_ASSETS, [self._asset_a]
        )

        # Assert
        self.assertEqual(candidates, [Sdf.Path(with_a.prim_path)])

    async def test_author_placements_creates_container_and_placement_specs(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a, translate=(1.0, 2.0, 3.0))

        # Act
        created = author_placements(self._layer, [record])

        # Assert
        self.assertEqual(created, [record.prim_path])
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        self.assertEqual(container.specifier, Sdf.SpecifierDef)
        self.assertEqual(container.typeName, "Xform")
        self.assertTrue(container.attributes[IS_REMIX_SCATTER_ATTR].custom)
        self.assertEqual(container.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertTrue(container.attributes[SCATTER_BRUSH_ID_ATTR].custom)
        self.assertEqual(container.attributes[SCATTER_BRUSH_ID_ATTR].default, "Default")
        self.assertFalse(container.hasReferences)
        spec = self._layer.GetPrimAtPath(record.prim_path)
        self.assertEqual(spec.specifier, Sdf.SpecifierDef)
        self.assertEqual(spec.typeName, "Xform")
        self.assertEqual(list(spec.referenceList.prependedItems), [Sdf.Reference(assetPath=self._asset_a)])
        self.assertEqual(spec.attributes[IS_REMIX_REF_ATTR].default, True)
        self.assertTrue(spec.attributes[IS_REMIX_REF_ATTR].custom)
        self.assertEqual(spec.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertTrue(spec.attributes[IS_REMIX_SCATTER_ATTR].custom)
        self.assertEqual(spec.attributes[SCATTER_ASSET_ATTR].default, self._asset_a)
        self.assertTrue(spec.attributes[SCATTER_ASSET_ATTR].custom)
        self.assertEqual(spec.attributes["xformOp:translate"].typeName, Sdf.ValueTypeNames.Double3)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(spec.attributes["xformOp:rotateXYZ"].typeName, Sdf.ValueTypeNames.Float3)
        self.assertEqual(spec.attributes["xformOp:rotateXYZ"].default, Gf.Vec3f(0.0, 0.0, 90.0))
        self.assertEqual(spec.attributes["xformOp:scale"].typeName, Sdf.ValueTypeNames.Float3)
        self.assertEqual(spec.attributes["xformOp:scale"].default, Gf.Vec3f(2.0, 2.0, 2.0))
        self.assertEqual(spec.attributes["xformOpOrder"].typeName, Sdf.ValueTypeNames.TokenArray)
        self.assertEqual(spec.attributes["xformOpOrder"].variability, Sdf.VariabilityUniform)
        self.assertEqual(list(spec.attributes["xformOpOrder"].default), _XFORM_OP_ORDER)
        prim = self._stage.GetPrimAtPath(record.prim_path)
        self.assertTrue(prim.IsValid())
        self.assertTrue(prim.GetChild("Cube").IsValid())

    async def test_author_placements_without_materials_authors_no_texture_specs(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)

        # Act
        author_placements(self._layer, [record])

        # Assert
        spec = self._layer.GetPrimAtPath(record.prim_path)
        self.assertEqual(list(spec.nameChildren), [])

    async def test_author_placements_with_materials_authors_the_texture_inputs_under_the_placement(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        materials = {
            self._asset_a: [
                {
                    "shader_rel_path": "XForms/Looks/brick/Shader",
                    "inputs": {
                        "inputs:diffuse_texture": "./textures/brick.a.rtex.dds",
                        "inputs:normalmap_texture": "./textures/brick.n.rtex.dds",
                    },
                    "encoding": 0,
                }
            ]
        }

        # Act
        author_placements(self._layer, [record], materials)

        # Assert
        shader = self._layer.GetPrimAtPath(f"{record.prim_path}/XForms/Looks/brick/Shader")
        self.assertIsNotNone(shader)
        diffuse = shader.attributes["inputs:diffuse_texture"]
        self.assertEqual(diffuse.typeName, Sdf.ValueTypeNames.Asset)
        self.assertEqual(diffuse.default.path, "./textures/brick.a.rtex.dds")
        self.assertEqual(shader.attributes["inputs:normalmap_texture"].default.path, "./textures/brick.n.rtex.dds")

    async def test_author_placements_with_materials_authors_the_normal_encoding_as_an_int(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        materials = {self._asset_a: [_material_override(encoding=0)]}

        # Act
        author_placements(self._layer, [record], materials)

        # Assert
        encoding = self._layer.GetPrimAtPath(f"{record.prim_path}/XForms/Looks/brick/Shader").attributes[
            "inputs:encoding"
        ]
        self.assertEqual(encoding.typeName, Sdf.ValueTypeNames.Int)
        self.assertEqual(encoding.default, 0)

    async def test_author_placements_creates_the_shader_ancestors_as_over_specs(self):
        # The chain has to stay an override so it composes onto the referenced asset instead of defining new prims.
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)

        # Act
        author_placements(self._layer, [record], {self._asset_a: [_material_override()]})

        # Assert
        for relative_path in ("XForms", "XForms/Looks", "XForms/Looks/brick", "XForms/Looks/brick/Shader"):
            spec = self._layer.GetPrimAtPath(f"{record.prim_path}/{relative_path}")
            self.assertEqual(spec.specifier, Sdf.SpecifierOver, relative_path)

    async def test_author_placements_does_not_overwrite_an_existing_texture_opinion(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        author_placements(self._layer, [record], {self._asset_a: [_material_override()]})
        shader_path = f"{record.prim_path}/XForms/Looks/brick/Shader"
        self._layer.GetPrimAtPath(shader_path).attributes["inputs:diffuse_texture"].default = Sdf.AssetPath(
            "./mine.dds"
        )

        # Act
        author_placements(
            self._layer,
            [_make_record("s_000000000002", self._asset_a)],
            {self._asset_a: [_material_override()]},
        )
        author_placements(self._layer, [record], {self._asset_a: [_material_override()]})

        # Assert
        held = self._layer.GetPrimAtPath(shader_path).attributes["inputs:diffuse_texture"].default
        self.assertEqual(held.path, "./mine.dds")

    async def test_author_placements_of_one_asset_gives_every_placement_its_own_values_and_texture_inputs(self):
        # Arrange - three placements of one asset: two record a surface of different lengths, one records none
        with_heading = dataclasses.replace(
            _make_record("s_000000000001", self._asset_a, translate=(1.0, 2.0, 3.0)),
            origin=(1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0),
            key=11,
        )
        without_heading = dataclasses.replace(
            _make_record("s_000000000002", self._asset_a, translate=(4.0, 5.0, 6.0)),
            origin=(4.0, 5.0, 6.0, 0.0, 1.0, 0.0),
            rotate_xyz=(10.0, 20.0, 30.0),
            scale=(0.5, 0.5, 0.5),
            key=22,
        )
        without_origin = dataclasses.replace(
            _make_record("s_000000000003", self._asset_a, translate=(7.0, 8.0, 9.0)), key=33
        )
        records = [with_heading, without_heading, without_origin]

        # Act
        author_placements(self._layer, records, {self._asset_a: [_material_override(encoding=2)]})

        # Assert
        for record in records:
            with self.subTest(title=record.prim_name):
                spec = self._layer.GetPrimAtPath(record.prim_path)
                attributes = spec.attributes
                self.assertEqual(tuple(attributes["xformOp:translate"].default), record.translate)
                self.assertEqual(tuple(attributes["xformOp:rotateXYZ"].default), record.rotate_xyz)
                self.assertEqual(tuple(attributes["xformOp:scale"].default), record.scale)
                self.assertEqual(attributes[SCATTER_KEY_ATTR].default, record.key)
                self.assertEqual(
                    attributes[SCATTER_TRANSFORM_KEY_ATTR].default,
                    transform_key(record.translate, record.rotate_xyz, record.scale),
                )
                recorded = attributes.get(SCATTER_ORIGIN_ATTR)
                self.assertEqual(() if recorded is None else tuple(recorded.default), record.origin)
                self.assertEqual(spec.referenceList.prependedItems[0].assetPath, self._asset_a)
                shader = self._layer.GetPrimAtPath(f"{record.prim_path}/XForms/Looks/brick/Shader")
                self.assertEqual(
                    shader.attributes["inputs:diffuse_texture"].default.path, "./textures/brick.a.rtex.dds"
                )
                self.assertEqual(shader.attributes["inputs:encoding"].default, 2)

    async def test_author_placements_given_templates_builds_one_per_asset_however_many_calls_author_it(self):
        # Arrange - a stroke authors stamp by stamp, a placement or two at a time
        templates: dict = {}
        first = _make_record("s_000000000001", self._asset_a, translate=(1.0, 2.0, 3.0))
        second = _make_record("s_000000000002", self._asset_a, translate=(4.0, 5.0, 6.0))
        author_placements(self._layer, [first], None, templates)
        built_by_the_first_call = dict(templates)

        # Act
        author_placements(self._layer, [second], None, templates)

        # Assert - nothing new was built, and the second placement still has its own values
        self.assertEqual(len(built_by_the_first_call), 1)
        self.assertEqual(templates, built_by_the_first_call)
        spec = self._layer.GetPrimAtPath(second.prim_path)
        self.assertEqual(tuple(spec.attributes["xformOp:translate"].default), second.translate)

    async def test_author_placements_with_materials_for_another_asset_authors_nothing(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)

        # Act
        author_placements(self._layer, [record], {self._asset_b: [_material_override()]})

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(f"{record.prim_path}/XForms/Looks/brick/Shader"))

    async def test_remove_placements_deletes_the_texture_overrides_with_the_placement(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        author_placements(self._layer, [record], {self._asset_a: [_material_override()]})

        # Act
        remove_placements(self._layer, [record.prim_path])

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(record.prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_snapshot_and_restore_round_trip_the_texture_overrides(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        author_placements(self._layer, [record], {self._asset_a: [_material_override()]})
        snapshot = snapshot_prims(self._layer, [record.prim_path])
        remove_placements(self._layer, [record.prim_path])

        # Act
        restore_prims(self._layer, snapshot, [record.prim_path])

        # Assert
        shader = self._layer.GetPrimAtPath(f"{record.prim_path}/XForms/Looks/brick/Shader")
        self.assertIsNotNone(shader)
        self.assertEqual(shader.attributes["inputs:diffuse_texture"].default.path, "./textures/brick.a.rtex.dds")

    async def test_author_placements_skips_existing_names(self):
        # Arrange
        original = _make_record("s_000000000001", self._asset_a, translate=(1.0, 2.0, 3.0))
        self._author(original)
        duplicate = _make_record("s_000000000001", self._asset_a, translate=(9.0, 9.0, 9.0))

        # Act
        created = author_placements(self._layer, [duplicate])

        # Assert
        self.assertEqual(created, [])
        spec = self._layer.GetPrimAtPath(original.prim_path)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(len(self._layer.GetPrimAtPath(_CONTAINER_PATH).nameChildren), 1)

    async def test_author_placements_with_invalid_prim_name_creates_nothing(self):
        # Arrange
        record = _make_record("s_bad name", self._asset_a)

        # Act
        created = author_placements(self._layer, [record])

        # Assert
        self.assertEqual(created, [])
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_remove_placements_deletes_specs_and_empty_container(self):
        # Arrange
        first = _make_record("s_000000000001", self._asset_a)
        second = _make_record("s_000000000002", self._asset_a)
        self._author(first, second)

        # Act
        remove_placements(self._layer, [first.prim_path, second.prim_path])

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(first.prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(second.prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))
        self.assertIsNotNone(self._layer.GetPrimAtPath(_PROTOTYPE_ROOT))

    async def test_remove_placements_keeps_container_with_remaining_children(self):
        # Arrange
        first = _make_record("s_000000000001", self._asset_a)
        second = _make_record("s_000000000002", self._asset_a)
        self._author(first, second)

        # Act
        remove_placements(self._layer, [first.prim_path])

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(first.prim_path))
        self.assertIsNotNone(self._layer.GetPrimAtPath(second.prim_path))
        self.assertEqual(list(self._layer.GetPrimAtPath(_CONTAINER_PATH).nameChildren.keys()), ["s_000000000002"])

    async def test_remove_placements_without_container_cleanup_leaves_empty_container(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        self._author(record)

        # Act
        remove_placements(self._layer, [record.prim_path], remove_empty_containers=False)

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(record.prim_path))
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        self.assertEqual(container.specifier, Sdf.SpecifierDef)
        self.assertEqual(len(container.nameChildren), 0)

    async def test_remove_placements_ignores_missing_paths(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        self._author(record)

        # Act
        remove_placements(self._layer, [f"{_CONTAINER_PATH}/s_00000missing"])

        # Assert
        self.assertIsNotNone(self._layer.GetPrimAtPath(record.prim_path))
        self.assertIsNotNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_restore_prims_after_snapshot_and_removal_round_trips_attributes(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a, translate=(4.0, 5.0, 6.0))
        self._author(record)
        snapshot = snapshot_prims(self._layer, [record.prim_path])
        remove_placements(self._layer, [record.prim_path])

        # Act
        restore_prims(self._layer, snapshot, [record.prim_path])

        # Assert
        spec = self._layer.GetPrimAtPath(record.prim_path)
        self.assertEqual(spec.specifier, Sdf.SpecifierDef)
        self.assertEqual(spec.typeName, "Xform")
        self.assertEqual(list(spec.referenceList.prependedItems), [Sdf.Reference(assetPath=self._asset_a)])
        self.assertEqual(spec.attributes[IS_REMIX_REF_ATTR].default, True)
        self.assertEqual(spec.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertEqual(spec.attributes[SCATTER_ASSET_ATTR].default, self._asset_a)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(4.0, 5.0, 6.0))
        self.assertEqual(spec.attributes["xformOp:rotateXYZ"].default, Gf.Vec3f(0.0, 0.0, 90.0))
        self.assertEqual(spec.attributes["xformOp:scale"].default, Gf.Vec3f(2.0, 2.0, 2.0))
        self.assertEqual(list(spec.attributes["xformOpOrder"].default), _XFORM_OP_ORDER)
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        self.assertEqual(container.specifier, Sdf.SpecifierDef)
        self.assertEqual(container.typeName, "Xform")
        self.assertEqual(container.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertEqual(container.attributes[SCATTER_BRUSH_ID_ATTR].default, "Default")
        self.assertTrue(self._stage.GetPrimAtPath(record.prim_path).IsValid())

    async def test_snapshot_prims_copies_only_existing_specs(self):
        # Arrange
        record = _make_record("s_000000000001", self._asset_a)
        self._author(record)
        missing_path = f"{_CONTAINER_PATH}/s_00000missing"

        # Act
        snapshot = snapshot_prims(self._layer, [record.prim_path, missing_path])

        # Assert
        self.assertTrue(snapshot.anonymous)
        self.assertIsNotNone(snapshot.GetPrimAtPath(record.prim_path))
        self.assertIsNone(snapshot.GetPrimAtPath(missing_path))
        self.assertEqual(snapshot.GetPrimAtPath(record.prim_path).attributes[SCATTER_ASSET_ATTR].default, self._asset_a)
        self.assertEqual(list(snapshot.GetPrimAtPath(_CONTAINER_PATH).nameChildren.keys()), ["s_000000000001"])

    async def test_snapshot_prims_into_existing_snapshot_accumulates_specs_in_that_layer(self):
        # Arrange
        first = _make_record("s_000000000001", self._asset_a)
        second = _make_record("s_000000000002", self._asset_a)
        self._author(first, second)
        snapshot = snapshot_prims(self._layer, [first.prim_path])

        # Act
        result = snapshot_prims(self._layer, [second.prim_path], into=snapshot)

        # Assert
        self.assertIs(result, snapshot)
        self.assertEqual(
            list(snapshot.GetPrimAtPath(_CONTAINER_PATH).nameChildren.keys()), ["s_000000000001", "s_000000000002"]
        )
        self.assertEqual(snapshot.GetPrimAtPath(second.prim_path).attributes[SCATTER_ASSET_ATTR].default, self._asset_a)

    async def test_snapshot_prims_into_existing_snapshot_copies_definition_of_new_container(self):
        # Arrange
        first = _make_record("s_000000000001", self._asset_a)
        second = _make_record("s_000000000002", self._asset_a, container_path=_OTHER_CONTAINER_PATH)
        self._author(first, second)
        snapshot = snapshot_prims(self._layer, [first.prim_path])

        # Act
        snapshot_prims(self._layer, [second.prim_path], into=snapshot)

        # Assert
        container = snapshot.GetPrimAtPath(_OTHER_CONTAINER_PATH)
        self.assertEqual(container.specifier, Sdf.SpecifierDef)
        self.assertEqual(container.typeName, "Xform")
        self.assertEqual(container.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertEqual(container.attributes[SCATTER_BRUSH_ID_ATTR].default, "Default")

    async def test_restore_prims_from_accumulated_snapshot_redefines_every_removed_container(self):
        # Arrange
        self._stage.DefinePrim(_OTHER_PROTOTYPE_ROOT, "Xform")
        first = _make_record("s_000000000001", self._asset_a)
        second = _make_record("s_000000000002", self._asset_a, container_path=_OTHER_CONTAINER_PATH)
        self._author(first, second)
        snapshot = snapshot_prims(self._layer, [first.prim_path])
        remove_placements(self._layer, [first.prim_path])
        snapshot_prims(self._layer, [second.prim_path], into=snapshot)
        remove_placements(self._layer, [second.prim_path])
        self.assertIsNone(self._layer.GetPrimAtPath(_OTHER_CONTAINER_PATH))

        # Act
        restore_prims(self._layer, snapshot, [first.prim_path, second.prim_path])

        # Assert
        for container_path in (_CONTAINER_PATH, _OTHER_CONTAINER_PATH):
            self.assertEqual(self._layer.GetPrimAtPath(container_path).specifier, Sdf.SpecifierDef)
            self.assertTrue(self._stage.GetPrimAtPath(container_path).IsDefined())
        self.assertTrue(self._stage.GetPrimAtPath(first.prim_path).IsDefined())
        self.assertTrue(self._stage.GetPrimAtPath(second.prim_path).IsDefined())

    async def test_restore_prims_ignores_paths_missing_from_snapshot(self):
        # Arrange
        snapshot = Sdf.Layer.CreateAnonymous()
        missing_path = f"{_CONTAINER_PATH}/s_00000missing"

        # Act
        restore_prims(self._layer, snapshot, [missing_path])

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(missing_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    def _author_patch(self, count: int, container_path: str = _CONTAINER_PATH) -> list[PlacementRecord]:
        """Author ``count`` placements into one container and return their records."""
        records = [
            _make_record(
                f"s_{container_path[-2:]}{index:010d}", self._asset_a, (float(index), 0.0, 0.0), container_path
            )
            for index in range(count)
        ]
        self._author(*records)
        return records

    def _assert_is_scatter_container(self, layer: Sdf.Layer, container_path: str) -> None:
        container = layer.GetPrimAtPath(container_path)
        self.assertIsNotNone(container, container_path)
        self.assertEqual(container.specifier, Sdf.SpecifierDef)
        self.assertEqual(container.typeName, "Xform")
        self.assertEqual(container.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertEqual(container.attributes[SCATTER_BRUSH_ID_ATTR].default, "Default")

    def _child_names(self, layer: Sdf.Layer, container_path: str) -> list[str]:
        return sorted(layer.GetPrimAtPath(container_path).nameChildren.keys())

    async def test_remove_placements_of_every_child_of_two_containers_deletes_both_containers(self):
        # Arrange
        self._stage.DefinePrim(_OTHER_PROTOTYPE_ROOT, "Xform")
        records = self._author_patch(3) + self._author_patch(2, _OTHER_CONTAINER_PATH)

        # Act
        remove_placements(self._layer, [record.prim_path for record in records])

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))
        self.assertIsNone(self._layer.GetPrimAtPath(_OTHER_CONTAINER_PATH))
        self.assertIsNotNone(self._layer.GetPrimAtPath(_PROTOTYPE_ROOT))
        self.assertIsNotNone(self._layer.GetPrimAtPath(_OTHER_PROTOTYPE_ROOT))

    async def test_remove_placements_of_every_child_of_a_referencing_container_keeps_the_container(self):
        # Arrange - a container that references something holds more than its placements
        records = self._author_patch(2)
        self._layer.GetPrimAtPath(_CONTAINER_PATH).referenceList.prependedItems.append(
            Sdf.Reference(assetPath=self._asset_b)
        )

        # Act
        remove_placements(self._layer, [record.prim_path for record in records])

        # Assert
        self.assertEqual(self._child_names(self._layer, _CONTAINER_PATH), [])

    async def test_remove_placements_of_every_child_of_a_parent_that_is_no_container_keeps_the_parent(self):
        # Arrange
        group_path = f"{_PROTOTYPE_ROOT}/group"
        records = self._author_patch(2, group_path)

        # Act
        remove_placements(self._layer, [record.prim_path for record in records])

        # Assert
        self.assertEqual(self._child_names(self._layer, group_path), [])

    async def test_remove_placements_of_most_of_a_large_container_rebuilds_it_from_the_children_it_keeps(self):
        # Arrange - enough children leave that deleting them one by one would cost more than copying the two that stay
        records = self._author_patch(202)
        kept = [records[0], records[-1]]
        nested_path = Sdf.Path(kept[0].prim_path).AppendChild("Looks")
        Sdf.CreatePrimInLayer(self._layer, nested_path).customData = {"kept": True}
        removed = [record.prim_path for record in records[1:-1]]

        # Act
        with patch.object(placement_module, "_rebuild_without", wraps=placement_module._rebuild_without) as rebuild:
            remove_placements(self._layer, removed)

        # Assert
        rebuild.assert_called_once()
        self._assert_is_scatter_container(self._layer, _CONTAINER_PATH)
        self.assertEqual(
            list(self._layer.GetPrimAtPath(_CONTAINER_PATH).nameChildren.keys()),
            [record.prim_name for record in kept],
        )
        for record in kept:
            spec = self._layer.GetPrimAtPath(record.prim_path)
            self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(*record.translate))
            self.assertTrue(self._stage.GetPrimAtPath(record.prim_path).IsDefined())
        self.assertEqual(dict(self._layer.GetPrimAtPath(nested_path).customData), {"kept": True})

    async def test_remove_placements_of_a_few_of_a_large_container_deletes_them_child_by_child(self):
        # Arrange
        records = self._author_patch(202)
        removed = [record.prim_path for record in records[:3]]

        # Act
        with patch.object(placement_module, "_rebuild_without", wraps=placement_module._rebuild_without) as rebuild:
            remove_placements(self._layer, removed)

        # Assert
        rebuild.assert_not_called()
        self.assertEqual(
            self._child_names(self._layer, _CONTAINER_PATH), sorted(record.prim_name for record in records[3:])
        )

    async def test_remove_placements_of_a_whole_container_removes_the_overs_authoring_it_created(self):
        # Arrange - a mod layer that never touched the mesh: painting on it creates every ancestor as an empty over
        layer = Sdf.Layer.CreateAnonymous()
        record = _make_record("s_000000000001", self._asset_a)
        author_placements(layer, [record])
        self.assertEqual(layer.GetPrimAtPath(_PROTOTYPE_ROOT).specifier, Sdf.SpecifierOver)

        # Act
        remove_placements(layer, [record.prim_path])

        # Assert
        self.assertEqual(len(layer.rootPrims), 0)

    async def test_remove_placements_of_the_last_child_removes_the_overs_authoring_it_created(self):
        # Arrange - an erase stroke: the container empties over two stamps, and the second also names a path long gone
        layer = Sdf.Layer.CreateAnonymous()
        records = [_make_record(f"s_00000000000{index}", self._asset_a) for index in range(2)]
        author_placements(layer, records)
        remove_placements(layer, [records[0].prim_path])

        # Act
        remove_placements(layer, [records[1].prim_path, f"{_CONTAINER_PATH}/s_00000missing"])

        # Assert
        self.assertEqual(len(layer.rootPrims), 0)

    async def test_remove_placements_of_a_whole_container_keeps_a_prototype_over_holding_an_opinion(self):
        # Arrange - the mod already overrides something on the mesh the scatter was painted on
        layer = Sdf.Layer.CreateAnonymous()
        record = _make_record("s_000000000001", self._asset_a)
        author_placements(layer, [record])
        layer.GetPrimAtPath(_PROTOTYPE_ROOT).customData = {"edited": True}

        # Act
        remove_placements(layer, [record.prim_path])

        # Assert
        self.assertIsNone(layer.GetPrimAtPath(_CONTAINER_PATH))
        self.assertEqual(dict(layer.GetPrimAtPath(_PROTOTYPE_ROOT).customData), {"edited": True})

    async def test_prune_inert_overs_stops_at_the_first_ancestor_that_is_defined(self):
        # Arrange
        layer = Sdf.Layer.CreateAnonymous()
        Sdf.CreatePrimInLayer(layer, "/World/group/leaf")
        layer.GetPrimAtPath("/World").specifier = Sdf.SpecifierDef

        # Act
        prune_inert_overs(layer, Sdf.Path("/World/group/leaf"))

        # Assert
        self.assertIsNotNone(layer.GetPrimAtPath("/World"))
        self.assertEqual(len(layer.GetPrimAtPath("/World").nameChildren), 0)

    async def test_prune_inert_overs_keeps_an_over_that_still_has_a_child(self):
        # Arrange
        layer = Sdf.Layer.CreateAnonymous()
        Sdf.CreatePrimInLayer(layer, "/World/group/leaf")
        Sdf.CreatePrimInLayer(layer, "/World/group/other").customData = {"edited": True}

        # Act
        prune_inert_overs(layer, Sdf.Path("/World/group/leaf"))

        # Assert
        self.assertEqual(self._child_names(layer, "/World/group"), ["other"])

    async def test_snapshot_prims_of_every_child_copies_the_container_definition_and_children(self):
        # Arrange
        records = self._author_patch(3)

        # Act
        snapshot = snapshot_prims(self._layer, [record.prim_path for record in records])

        # Assert
        self._assert_is_scatter_container(snapshot, _CONTAINER_PATH)
        self.assertEqual(self._child_names(snapshot, _CONTAINER_PATH), sorted(record.prim_name for record in records))

    async def test_restore_prims_of_every_child_after_the_container_was_deleted_restores_container_and_children(self):
        # Arrange
        records = self._author_patch(3)
        paths = [record.prim_path for record in records]
        snapshot = snapshot_prims(self._layer, paths)
        remove_placements(self._layer, paths)
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

        # Act
        restore_prims(self._layer, snapshot, paths)

        # Assert
        self._assert_is_scatter_container(self._layer, _CONTAINER_PATH)
        self.assertEqual(
            self._child_names(self._layer, _CONTAINER_PATH), sorted(record.prim_name for record in records)
        )
        for record in records:
            spec = self._layer.GetPrimAtPath(record.prim_path)
            self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(*record.translate))
            self.assertTrue(self._stage.GetPrimAtPath(record.prim_path).IsDefined())

    async def test_restore_prims_of_a_subset_of_a_whole_container_snapshot_restores_only_that_subset(self):
        # Arrange
        records = self._author_patch(3)
        paths = [record.prim_path for record in records]
        snapshot = snapshot_prims(self._layer, paths)
        remove_placements(self._layer, paths)

        # Act
        restore_prims(self._layer, snapshot, [records[0].prim_path])

        # Assert
        self._assert_is_scatter_container(self._layer, _CONTAINER_PATH)
        self.assertEqual(self._child_names(self._layer, _CONTAINER_PATH), [records[0].prim_name])

    async def test_restore_prims_into_a_container_that_still_exists_keeps_its_other_children(self):
        # Arrange
        records = self._author_patch(2)
        snapshot = snapshot_prims(self._layer, [records[0].prim_path])
        remove_placements(self._layer, [records[0].prim_path])

        # Act
        restore_prims(self._layer, snapshot, [records[0].prim_path])

        # Assert
        self.assertEqual(
            self._child_names(self._layer, _CONTAINER_PATH), sorted(record.prim_name for record in records)
        )

    async def test_snapshot_prims_into_a_snapshot_already_holding_the_container_keeps_its_earlier_children(self):
        # Arrange - an erase stroke: the first stamp took one placement, the next one takes the last
        records = self._author_patch(2)
        snapshot = snapshot_prims(self._layer, [records[0].prim_path])
        remove_placements(self._layer, [records[0].prim_path])

        # Act
        snapshot_prims(self._layer, [records[1].prim_path], into=snapshot)

        # Assert
        self.assertEqual(self._child_names(snapshot, _CONTAINER_PATH), sorted(record.prim_name for record in records))

    async def test_restore_prims_from_an_erase_snapshot_built_stamp_by_stamp_restores_every_child(self):
        # Arrange
        records = self._author_patch(3)
        snapshot = snapshot_prims(self._layer, [records[0].prim_path])
        remove_placements(self._layer, [records[0].prim_path])
        snapshot_prims(self._layer, [records[1].prim_path, records[2].prim_path], into=snapshot)
        remove_placements(self._layer, [records[1].prim_path, records[2].prim_path])
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

        # Act
        restore_prims(self._layer, snapshot, [record.prim_path for record in records])

        # Assert
        self._assert_is_scatter_container(self._layer, _CONTAINER_PATH)
        self.assertEqual(
            self._child_names(self._layer, _CONTAINER_PATH), sorted(record.prim_name for record in records)
        )
        self.assertTrue(all(self._stage.GetPrimAtPath(record.prim_path).IsDefined() for record in records))


class TestPlacementPool(omni.kit.test.AsyncTestCase):
    def _pool(self) -> PlacementPool:
        """Three placements on the X axis at 0, 10 and 100."""
        paths = [Sdf.Path(f"{_CONTAINER_PATH}/s_00000000000{index}") for index in range(3)]
        return PlacementPool(paths, np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [100.0, 0.0, 0.0]]))

    async def test_take_within_returns_the_placements_within_the_radius_in_pool_order(self):
        # Arrange
        pool = self._pool()

        # Act
        taken = pool.take_within(Gf.Vec3d(5.0, 0.0, 0.0), 5.0)

        # Assert
        self.assertEqual(
            taken, [Sdf.Path(f"{_CONTAINER_PATH}/s_000000000000"), Sdf.Path(f"{_CONTAINER_PATH}/s_000000000001")]
        )

    async def test_take_within_takes_the_placements_it_returns_out_of_the_pool(self):
        # Arrange
        pool = self._pool()
        pool.take_within(Gf.Vec3d(0.0, 0.0, 0.0), 20.0)

        # Act
        taken_again = pool.take_within(Gf.Vec3d(0.0, 0.0, 0.0), 20.0)

        # Assert
        self.assertEqual(taken_again, [])
        self.assertEqual(len(pool), 1)

    async def test_take_within_of_an_empty_pool_returns_nothing(self):
        # Arrange
        pool = PlacementPool([], np.empty((0, 3)))

        # Act
        taken = pool.take_within((0.0, 0.0, 0.0), 1000.0)

        # Assert
        self.assertEqual(taken, [])

    async def test_take_within_reaches_a_placement_through_the_surface_point_it_stands_on(self):
        # Arrange - two placements raised 500 above the surface points at 0 and at 100
        paths = [Sdf.Path(f"{_CONTAINER_PATH}/s_00000000000{index}") for index in range(2)]
        positions = np.array([[0.0, 0.0, 500.0], [100.0, 0.0, 500.0]])
        surface_positions = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
        pool = PlacementPool(paths, positions, surface_positions)

        # Act
        taken = pool.take_within((0.0, 0.0, 0.0), 10.0)

        # Assert
        self.assertEqual(taken, [paths[0]])
