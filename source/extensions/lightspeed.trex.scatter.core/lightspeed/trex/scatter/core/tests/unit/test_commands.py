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

import pathlib
import tempfile
from unittest import mock

import omni.kit.commands
import omni.kit.test
import omni.kit.undo
from lightspeed.common.constants import IS_REMIX_REF_ATTR
from lightspeed.trex.scatter.core import commands as _commands
from lightspeed.trex.scatter.core.commands import ScatterStrokeCommand, ScatterStrokeKind
from lightspeed.trex.scatter.core.constants import (
    CONTAINER_PREFIX,
    IS_REMIX_SCATTER_ATTR,
    SCATTER_ASSET_ATTR,
    SCATTER_BRUSH_ID_ATTR,
    SCATTER_ORIGIN_ATTR,
)
from lightspeed.trex.scatter.core.placement import (
    PlacementRecord,
    PlacementTransform,
    author_placements,
    remove_placements,
    snapshot_prims,
)
from pxr import Gf, Sdf, Usd

_PROTOTYPE_ROOT = "/RootNode/meshes/mesh_0123456789ABCDEF"
_CONTAINER_PATH = f"{_PROTOTYPE_ROOT}/{CONTAINER_PREFIX}default"
_MISSING_LAYER_IDENTIFIER = "anon:0x1:scatter_missing_layer.usda"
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


def _material_override() -> dict:
    """One shader override payload of the shape ``build_materials_payload`` produces."""
    return {
        "shader_rel_path": "XForms/Looks/brick/Shader",
        "inputs": {"inputs:diffuse_texture": "./textures/brick.a.rtex.dds"},
        "encoding": None,
    }


def _write_asset(temp_dir: tempfile.TemporaryDirectory, file_name: str) -> str:
    path = pathlib.Path(temp_dir.name) / "assets" / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_ASSET_USDA, encoding="utf-8")
    return path.as_posix()


def _make_record(
    name: str, asset_path: str, translate: tuple[float, float, float] = (1.0, 2.0, 3.0)
) -> PlacementRecord:
    return PlacementRecord(
        container_path=_CONTAINER_PATH,
        prim_name=name,
        asset_rel_path=asset_path,
        asset_abs_path=asset_path,
        translate=translate,
        rotate_xyz=(0.0, 0.0, 45.0),
        scale=(1.5, 1.5, 1.5),
        brush_id="Default",
    )


def _new_stage_with_prototype() -> Usd.Stage:
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim(_PROTOTYPE_ROOT, "Xform")
    return stage


class TestScatterStrokeCommand(omni.kit.test.AsyncTestCase):
    async def setUp(self):
        # The extension registers these commands on startup; register them here too so the test is self-contained,
        # and restore that startup registration in tearDown so later tests in the same process still find them.
        self._commands_were_registered = omni.kit.commands.get_command_class("ScatterStroke") is not None
        self._registered = omni.kit.commands.register_all_commands_in_module(_commands)
        omni.kit.undo.clear_stack()
        self._temp_dir = tempfile.TemporaryDirectory()
        self._asset = _write_asset(self._temp_dir, "cube.usda")
        self._stage = _new_stage_with_prototype()
        self._layer = self._stage.GetRootLayer()
        self._records = [
            _make_record("s_000000000001", self._asset, translate=(1.0, 2.0, 3.0)),
            _make_record("s_000000000002", self._asset, translate=(4.0, 5.0, 6.0)),
        ]

    async def tearDown(self):
        omni.kit.commands.unregister_module_commands(self._registered)
        if self._commands_were_registered:
            omni.kit.commands.register_all_commands_in_module(_commands)
        self._stage = None
        self._layer = None
        self._temp_dir.cleanup()

    def _execute_place(
        self,
        records: list[PlacementRecord],
        already_applied: bool = True,
        layer_identifier: str | None = None,
        materials: dict | None = None,
    ) -> tuple[bool, object]:
        return omni.kit.commands.execute(
            "ScatterStrokeCommand",
            context_name="",
            layer_identifier=self._layer.identifier if layer_identifier is None else layer_identifier,
            kind=ScatterStrokeKind.PLACE.value,
            records=[record.to_dict() for record in records],
            already_applied=already_applied,
            materials=materials,
        )

    async def _redo_place_with_materials(self) -> str:
        """Paint, undo and redo a stroke that carries a texture override; returns the shader path it authors."""
        materials = {self._asset: [_material_override()]}
        self._execute_place(self._records, already_applied=False, materials=materials)
        omni.kit.undo.undo()
        omni.kit.undo.redo()
        return f"{self._records[0].prim_path}/XForms/Looks/brick/Shader"

    def _execute_erase(
        self, prim_paths: list[str], snapshot_layer: Sdf.Layer | None, already_applied: bool = True
    ) -> tuple[bool, object]:
        return omni.kit.commands.execute(
            "ScatterStrokeCommand",
            context_name="",
            layer_identifier=self._layer.identifier,
            kind=ScatterStrokeKind.ERASE.value,
            prim_paths=prim_paths,
            snapshot_layer=snapshot_layer,
            already_applied=already_applied,
        )

    def _erase_live(self, record: PlacementRecord) -> Sdf.Layer:
        """Mimic a live erase stroke: author, snapshot, then remove the placement before the command is committed."""
        author_placements(self._layer, [record])
        snapshot = snapshot_prims(self._layer, [record.prim_path])
        remove_placements(self._layer, [record.prim_path])
        return snapshot

    def _container_child_names(self) -> list[str]:
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        return [] if container is None else list(container.nameChildren.keys())

    async def test_place_already_applied_first_execute_keeps_authored_prims_without_duplicates(self):
        # Arrange
        author_placements(self._layer, self._records)

        # Act
        success, _ = self._execute_place(self._records, already_applied=True)

        # Assert
        self.assertTrue(success)
        self.assertEqual(self._container_child_names(), ["s_000000000001", "s_000000000002"])
        spec = self._layer.GetPrimAtPath(self._records[0].prim_path)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))

    async def test_place_already_applied_undo_removes_created_specs_and_empty_container(self):
        # Arrange
        author_placements(self._layer, self._records)
        self._execute_place(self._records, already_applied=True)

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(self._records[0].prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(self._records[1].prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))
        self.assertIsNotNone(self._layer.GetPrimAtPath(_PROTOTYPE_ROOT))

    async def test_place_already_applied_undo_keeps_unrelated_sibling_placement(self):
        # Arrange
        sibling = _make_record("s_00000sibling", self._asset)
        author_placements(self._layer, [sibling])
        author_placements(self._layer, self._records)
        self._execute_place(self._records, already_applied=True)

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertEqual(self._container_child_names(), ["s_00000sibling"])
        self.assertEqual(self._layer.GetPrimAtPath(_CONTAINER_PATH).specifier, Sdf.SpecifierDef)

    async def test_place_already_applied_redo_recreates_specs(self):
        # Arrange
        author_placements(self._layer, self._records)
        self._execute_place(self._records, already_applied=True)
        omni.kit.undo.undo()

        # Act
        omni.kit.undo.redo()

        # Assert
        self.assertEqual(self._container_child_names(), ["s_000000000001", "s_000000000002"])
        spec = self._layer.GetPrimAtPath(self._records[1].prim_path)
        self.assertEqual(list(spec.referenceList.prependedItems), [Sdf.Reference(assetPath=self._asset)])
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(4.0, 5.0, 6.0))
        self.assertEqual(spec.attributes[IS_REMIX_REF_ATTR].default, True)
        self.assertTrue(self._stage.GetPrimAtPath(self._records[1].prim_path).IsValid())

    async def test_place_not_applied_do_authors_specs(self):
        # Arrange
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

        # Act
        success, created = self._execute_place(self._records, already_applied=False)

        # Assert
        self.assertTrue(success)
        self.assertEqual(created, [record.prim_path for record in self._records])
        self.assertEqual(self._container_child_names(), ["s_000000000001", "s_000000000002"])
        self.assertEqual(
            self._layer.GetPrimAtPath(_CONTAINER_PATH).attributes[SCATTER_BRUSH_ID_ATTR].default, "Default"
        )

    async def test_place_not_applied_on_disk_layer_authors_specs_in_that_layer(self):
        # Arrange
        layer = Sdf.Layer.CreateNew((pathlib.Path(self._temp_dir.name) / "mod.usda").as_posix())
        record = _make_record("s_000000000001", "./assets/cube.usda")

        # Act
        success, _ = self._execute_place([record], already_applied=False, layer_identifier=layer.identifier)

        # Assert
        self.assertTrue(success)
        spec = layer.GetPrimAtPath(record.prim_path)
        self.assertIsNotNone(spec)
        self.assertEqual(list(spec.referenceList.prependedItems), [Sdf.Reference(assetPath="./assets/cube.usda")])
        self.assertIsNone(self._layer.GetPrimAtPath(record.prim_path))

    async def test_erase_already_applied_undo_restores_prim_with_all_attributes(self):
        # Arrange
        record = self._records[0]
        snapshot = self._erase_live(record)
        self._execute_erase([record.prim_path], snapshot, already_applied=True)

        # Act
        omni.kit.undo.undo()

        # Assert
        spec = self._layer.GetPrimAtPath(record.prim_path)
        self.assertEqual(spec.specifier, Sdf.SpecifierDef)
        self.assertEqual(spec.typeName, "Xform")
        self.assertEqual(list(spec.referenceList.prependedItems), [Sdf.Reference(assetPath=self._asset)])
        self.assertEqual(spec.attributes[IS_REMIX_REF_ATTR].default, True)
        self.assertEqual(spec.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertEqual(spec.attributes[SCATTER_ASSET_ATTR].default, self._asset)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(spec.attributes["xformOp:rotateXYZ"].default, Gf.Vec3f(0.0, 0.0, 45.0))
        self.assertEqual(spec.attributes["xformOp:scale"].default, Gf.Vec3f(1.5, 1.5, 1.5))
        self.assertEqual(list(spec.attributes["xformOpOrder"].default), _XFORM_OP_ORDER)
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        self.assertEqual(container.specifier, Sdf.SpecifierDef)
        self.assertEqual(container.typeName, "Xform")
        self.assertEqual(container.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        self.assertTrue(self._stage.GetPrimAtPath(record.prim_path).IsValid())

    async def test_erase_already_applied_first_execute_is_a_no_op(self):
        # Arrange
        record = self._records[0]
        snapshot = self._erase_live(record)

        # Act
        success, _ = self._execute_erase([record.prim_path], snapshot, already_applied=True)

        # Assert
        self.assertTrue(success)
        self.assertIsNone(self._layer.GetPrimAtPath(record.prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_erase_already_applied_redo_removes_prim_again(self):
        # Arrange
        record = self._records[0]
        snapshot = self._erase_live(record)
        self._execute_erase([record.prim_path], snapshot, already_applied=True)
        omni.kit.undo.undo()

        # Act
        omni.kit.undo.redo()

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(record.prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))
        self.assertFalse(self._stage.GetPrimAtPath(record.prim_path).IsValid())

    async def test_erase_not_applied_do_removes_prims(self):
        # Arrange
        record = self._records[0]
        author_placements(self._layer, [record])

        # Act
        success, _ = self._execute_erase([record.prim_path], None, already_applied=False)

        # Assert
        self.assertTrue(success)
        self.assertIsNone(self._layer.GetPrimAtPath(record.prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_erase_not_applied_undo_restores_prims_from_internal_snapshot(self):
        # Arrange
        record = self._records[0]
        author_placements(self._layer, [record])
        self._execute_erase([record.prim_path], None, already_applied=False)

        # Act
        omni.kit.undo.undo()

        # Assert
        spec = self._layer.GetPrimAtPath(record.prim_path)
        self.assertIsNotNone(spec)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))
        self.assertEqual(self._layer.GetPrimAtPath(_CONTAINER_PATH).typeName, "Xform")

    async def test_missing_layer_on_do_logs_warning_and_does_not_raise(self):
        # Arrange
        with mock.patch.object(_commands.carb, "log_warn") as log_warn_mock:
            # Act
            success, _ = self._execute_place(
                self._records, already_applied=False, layer_identifier=_MISSING_LAYER_IDENTIFIER
            )

        # Assert
        self.assertTrue(success)
        log_warn_mock.assert_called_once()
        self.assertIn(_MISSING_LAYER_IDENTIFIER, log_warn_mock.call_args.args[0])
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_missing_layer_on_undo_logs_warning_and_does_not_raise(self):
        # Arrange
        with mock.patch.object(_commands.carb, "log_warn") as log_warn_mock:
            self._execute_place(self._records, already_applied=True, layer_identifier=_MISSING_LAYER_IDENTIFIER)
            log_warn_mock.reset_mock()

            # Act
            omni.kit.undo.undo()

        # Assert
        log_warn_mock.assert_called_once()
        self.assertIn(_MISSING_LAYER_IDENTIFIER, log_warn_mock.call_args.args[0])

    async def test_invalid_kind_raises_value_error(self):
        # Arrange
        kind = "SPRINKLE"

        # Act
        with self.assertRaises(ValueError):
            ScatterStrokeCommand(context_name="", layer_identifier=self._layer.identifier, kind=kind)

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_place_authors_the_texture_overrides_it_was_given(self):
        # Arrange
        materials = {self._asset: [_material_override()]}

        # Act
        self._execute_place(self._records, already_applied=False, materials=materials)

        # Assert
        shader = self._layer.GetPrimAtPath(f"{self._records[0].prim_path}/XForms/Looks/brick/Shader")
        self.assertIsNotNone(shader)
        self.assertEqual(shader.attributes["inputs:diffuse_texture"].default.path, "./textures/brick.a.rtex.dds")

    async def test_place_redo_reauthors_the_texture_overrides_from_the_command_payload(self):
        # The command never reaches back to the brush, so a redo must still work after the asset left the palette.
        # Arrange
        shader_path = await self._redo_place_with_materials()

        # Act
        shader = self._layer.GetPrimAtPath(shader_path)

        # Assert
        self.assertIsNotNone(shader)
        self.assertEqual(shader.attributes["inputs:diffuse_texture"].default.path, "./textures/brick.a.rtex.dds")

    async def test_place_undo_after_redo_removes_the_texture_overrides_again(self):
        # Arrange
        shader_path = await self._redo_place_with_materials()

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(shader_path))
        self.assertIsNone(self._layer.GetPrimAtPath(self._records[0].prim_path))

    def _edit_translate(self, record: PlacementRecord, translate: Gf.Vec3d) -> None:
        """Change a placement in the layer without an undo step, as a live edit of the brush preview does."""
        self._layer.GetPrimAtPath(record.prim_path).attributes["xformOp:translate"].default = translate

    def _translate_of(self, record: PlacementRecord) -> Gf.Vec3d:
        return self._layer.GetPrimAtPath(record.prim_path).attributes["xformOp:translate"].default

    def _make_command(self, kind: ScatterStrokeKind, already_applied: bool = True) -> ScatterStrokeCommand:
        return ScatterStrokeCommand(
            context_name="",
            layer_identifier=self._layer.identifier,
            kind=kind.value,
            records=self._records if kind == ScatterStrokeKind.PLACE else None,
            prim_paths=[record.prim_path for record in self._records] if kind == ScatterStrokeKind.ERASE else None,
            already_applied=already_applied,
        )

    async def test_place_redo_restores_an_edit_made_to_the_stroke_before_it_was_undone(self):
        # Arrange
        author_placements(self._layer, self._records)
        self._execute_place(self._records, already_applied=True)
        self._edit_translate(self._records[0], Gf.Vec3d(7.0, 8.0, 9.0))
        omni.kit.undo.undo()

        # Act
        omni.kit.undo.redo()

        # Assert - restored as it stood when undone, not re-authored from the records it was painted with
        self.assertEqual(self._translate_of(self._records[0]), Gf.Vec3d(7.0, 8.0, 9.0))
        self.assertEqual(self._translate_of(self._records[1]), Gf.Vec3d(4.0, 5.0, 6.0))

    async def test_place_second_redo_restores_an_edit_made_after_the_first_redo(self):
        # Arrange
        author_placements(self._layer, self._records)
        self._execute_place(self._records, already_applied=True)
        omni.kit.undo.undo()
        omni.kit.undo.redo()
        self._edit_translate(self._records[1], Gf.Vec3d(-1.0, -2.0, -3.0))
        omni.kit.undo.undo()

        # Act
        omni.kit.undo.redo()

        # Assert
        self.assertEqual(self._translate_of(self._records[1]), Gf.Vec3d(-1.0, -2.0, -3.0))

    async def test_kind_of_a_place_stroke_is_place(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.PLACE)

        # Act
        kind = command.kind

        # Assert
        self.assertEqual(kind, ScatterStrokeKind.PLACE)

    async def test_kind_of_an_erase_stroke_is_erase(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.ERASE)

        # Act
        kind = command.kind

        # Assert
        self.assertEqual(kind, ScatterStrokeKind.ERASE)

    async def test_layer_identifier_is_the_layer_the_stroke_edits(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.PLACE)

        # Act
        identifier = command.layer_identifier

        # Assert
        self.assertEqual(identifier, self._layer.identifier)

    async def test_created_paths_of_an_applied_place_stroke_lists_every_record(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.PLACE)

        # Act
        created = command.created_paths

        # Assert
        self.assertEqual(created, [record.prim_path for record in self._records])

    async def test_created_paths_of_a_place_stroke_not_yet_applied_is_empty_until_it_is_done(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.PLACE, already_applied=False)

        # Act
        created = command.created_paths

        # Assert
        self.assertEqual(created, [])

    async def test_created_paths_of_an_erase_stroke_is_empty(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.ERASE)

        # Act
        created = command.created_paths

        # Assert
        self.assertEqual(created, [])

    async def test_created_paths_returns_a_copy_the_caller_cannot_change_the_stroke_through(self):
        # Arrange
        command = self._make_command(ScatterStrokeKind.PLACE)

        # Act
        command.created_paths.clear()

        # Assert
        self.assertEqual(command.created_paths, [record.prim_path for record in self._records])


class TestScatterFloodCommand(omni.kit.test.AsyncTestCase):
    async def setUp(self):
        # The extension registers these commands on startup; register them here too so the test is self-contained,
        # and restore that startup registration in tearDown so later tests in the same process still find them.
        self._commands_were_registered = omni.kit.commands.get_command_class("ScatterStroke") is not None
        self._registered = omni.kit.commands.register_all_commands_in_module(_commands)
        omni.kit.undo.clear_stack()
        self._temp_dir = tempfile.TemporaryDirectory()
        self._asset = _write_asset(self._temp_dir, "cube.usda")
        self._stage = _new_stage_with_prototype()
        self._layer = self._stage.GetRootLayer()
        self._records = [
            _make_record("s_000000000001", self._asset, translate=(1.0, 2.0, 3.0)),
            _make_record("s_000000000002", self._asset, translate=(4.0, 5.0, 6.0)),
        ]

    async def tearDown(self):
        omni.kit.commands.unregister_module_commands(self._registered)
        if self._commands_were_registered:
            omni.kit.commands.register_all_commands_in_module(_commands)
        self._stage = None
        self._layer = None
        self._temp_dir.cleanup()

    def _execute_flood(self, layer_identifier: str | None = None) -> tuple[bool, object]:
        return omni.kit.commands.execute(
            "ScatterFloodCommand",
            context_name="",
            layer_identifier=self._layer.identifier if layer_identifier is None else layer_identifier,
            records=[record.to_dict() for record in self._records],
        )

    async def test_undo_of_a_flood_that_authored_nothing_still_gives_back_the_placements_it_merged(self):
        # Arrange - every name the flood asks for is taken, so it creates nothing, but it still merges what is loose
        author_placements(self._layer, self._records)
        omni.kit.commands.execute(
            "ScatterFloodCommand",
            context_name="",
            layer_identifier=self._layer.identifier,
            records=[record.to_dict() for record in self._records],
            instance=True,
        )
        merged_away = self._layer.GetPrimAtPath(self._records[0].prim_path) is None

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertTrue(merged_away)
        for record in self._records:
            self.assertIsNotNone(self._layer.GetPrimAtPath(record.prim_path), record.prim_name)

    async def test_do_authors_placements(self):
        # Arrange
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

        # Act
        success, created = self._execute_flood()

        # Assert
        self.assertTrue(success)
        self.assertEqual(created, [record.prim_path for record in self._records])
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        self.assertEqual(list(container.nameChildren.keys()), ["s_000000000001", "s_000000000002"])
        self.assertEqual(container.attributes[IS_REMIX_SCATTER_ATTR].default, True)
        spec = self._layer.GetPrimAtPath(self._records[0].prim_path)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))
        self.assertTrue(self._stage.GetPrimAtPath(self._records[0].prim_path).GetChild("Cube").IsValid())

    async def test_undo_removes_placements_and_empty_container(self):
        # Arrange
        self._execute_flood()

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(self._records[0].prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(self._records[1].prim_path))
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_redo_recreates_placements(self):
        # Arrange
        self._execute_flood()
        omni.kit.undo.undo()

        # Act
        omni.kit.undo.redo()

        # Assert
        container = self._layer.GetPrimAtPath(_CONTAINER_PATH)
        self.assertEqual(list(container.nameChildren.keys()), ["s_000000000001", "s_000000000002"])
        spec = self._layer.GetPrimAtPath(self._records[1].prim_path)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(4.0, 5.0, 6.0))

    async def test_missing_layer_logs_warning_and_does_not_raise(self):
        # Arrange
        with mock.patch.object(_commands.carb, "log_warn") as log_warn_mock:
            # Act
            success, created = self._execute_flood(layer_identifier=_MISSING_LAYER_IDENTIFIER)

        # Assert
        self.assertTrue(success)
        self.assertEqual(created, [])
        log_warn_mock.assert_called_once()
        self.assertIsNone(self._layer.GetPrimAtPath(_CONTAINER_PATH))

    async def test_flood_undo_removes_the_texture_overrides_with_the_placements(self):
        # Arrange
        materials = {self._asset: [_material_override()]}
        omni.kit.commands.execute(
            "ScatterFloodCommand",
            context_name="",
            layer_identifier=self._layer.identifier,
            records=[record.to_dict() for record in self._records],
            materials=materials,
        )
        shader_path = f"{self._records[0].prim_path}/XForms/Looks/brick/Shader"
        self.assertIsNotNone(self._layer.GetPrimAtPath(shader_path))

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertIsNone(self._layer.GetPrimAtPath(shader_path))


class TestScatterReapplyCommand(omni.kit.test.AsyncTestCase):
    """An edit of placements that already exist, undone and redone as one step, surfaces included."""

    async def setUp(self):
        # The extension registers these commands on startup; register them here too so the test is self-contained,
        # and restore that startup registration in tearDown so later tests in the same process still find them.
        self._commands_were_registered = omni.kit.commands.get_command_class("ScatterStroke") is not None
        self._registered = omni.kit.commands.register_all_commands_in_module(_commands)
        omni.kit.undo.clear_stack()
        self._temp_dir = tempfile.TemporaryDirectory()
        self._asset = _write_asset(self._temp_dir, "cube.usda")
        self._stage = _new_stage_with_prototype()
        self._layer = self._stage.GetRootLayer()
        self._record = _make_record("s_000000000001", self._asset, translate=(1.0, 2.0, 3.0))
        author_placements(self._layer, [self._record])

    async def tearDown(self):
        omni.kit.undo.clear_stack()
        omni.kit.commands.unregister_module_commands(self._registered)
        if self._commands_were_registered:
            omni.kit.commands.register_all_commands_in_module(_commands)
        self._stage = None
        self._layer = None
        self._temp_dir.cleanup()

    def _transform(self, translate: tuple[float, float, float], origin: tuple[float, ...] = ()) -> PlacementTransform:
        """The placement's transform at ``translate``, recording ``origin`` as its surface unless it is empty."""
        return PlacementTransform(
            prim_path=self._record.prim_path,
            translate=translate,
            rotate_xyz=self._record.rotate_xyz,
            scale=self._record.scale,
            origin=origin,
        )

    def _execute_move(self, unrecorded_origins: list[str] | None = None) -> None:
        """Move the placement, which recorded no surface, and record one for it, as a drag of the gizmo does."""
        omni.kit.commands.execute(
            "ScatterReapplyCommand",
            context_name="",
            layer_identifier=self._layer.identifier,
            before=[self._transform((1.0, 2.0, 3.0))],
            after=[self._transform((31.0, 2.0, 3.0), origin=(31.0, 2.0, 0.0, 0.0, 0.0, 1.0))],
            already_applied=False,
            unrecorded_origins=unrecorded_origins,
        )

    def _recorded_origin(self):
        """Return the surface the placement records, or None when it records none."""
        attribute = self._layer.GetPrimAtPath(self._record.prim_path).attributes.get(SCATTER_ORIGIN_ATTR)
        return None if attribute is None else attribute.default

    async def test_undo_of_an_edit_of_a_placement_that_recorded_no_surface_removes_the_one_it_recorded(self):
        # Arrange
        self._execute_move(unrecorded_origins=[self._record.prim_path])

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertIsNone(self._recorded_origin())
        spec = self._layer.GetPrimAtPath(self._record.prim_path)
        self.assertEqual(spec.attributes["xformOp:translate"].default, Gf.Vec3d(1.0, 2.0, 3.0))

    async def test_undo_of_an_edit_without_unrecorded_origins_leaves_the_recorded_surface_alone(self):
        # Arrange - a settings edit never records a surface, so its undo must not take one away
        self._execute_move()

        # Act
        omni.kit.undo.undo()

        # Assert
        self.assertEqual(tuple(self._recorded_origin()), (31.0, 2.0, 0.0, 0.0, 0.0, 1.0))

    async def test_redo_of_an_edit_of_a_placement_that_recorded_no_surface_records_it_again(self):
        # Arrange
        self._execute_move(unrecorded_origins=[self._record.prim_path])
        omni.kit.undo.undo()

        # Act
        omni.kit.undo.redo()

        # Assert
        self.assertEqual(tuple(self._recorded_origin()), (31.0, 2.0, 0.0, 0.0, 0.0, 1.0))
