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

import numpy as np
import omni.kit.app
import omni.kit.test
import omni.usd
from lightspeed.trex.scatter.core import preview as preview_module
from lightspeed.trex.scatter.core.constants import CONTAINER_PREFIX, INSTANCER_PREFIX, IS_REMIX_SCATTER_ATTR
from lightspeed.trex.scatter.core.geometry import MeshSurfaceCache
from lightspeed.trex.scatter.core.instancing import (
    InstancedEraser,
    instancers_of_selection,
    merge_loose_placements,
    split_instancers,
)
from lightspeed.trex.scatter.core.placement import PlacementRecord, author_placements, scene_scatter_cost
from lightspeed.trex.scatter.core.preview import (
    InstancerViewportPreview,
    clear_instancer_preview,
    flush_instancer_previews,
    preview_path_for,
    sync_instancer_preview,
)
from lightspeed.trex.scatter.core.reapply import is_inside_instancer
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

_PROTOTYPE_ROOT = "/RootNode/meshes/mesh_0123456789ABCDEF"
_CONTAINER_PATH = f"{_PROTOTYPE_ROOT}/{CONTAINER_PREFIX}default"
_INSTANCER_PATH = f"{_PROTOTYPE_ROOT}/{INSTANCER_PREFIX}default"
_ASSET_USDA = """#usda 1.0
(
    defaultPrim = "Root"
    upAxis = "Z"
)

def Xform "Root"
{
    def Mesh "Blade"
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 0, 10)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
    }
}
"""


def _records(asset: str, count: int, start: int = 0) -> list[PlacementRecord]:
    return [
        PlacementRecord(
            container_path=_CONTAINER_PATH,
            prim_name=f"s_{index:012x}",
            asset_rel_path=asset,
            asset_abs_path=asset,
            translate=(25.0 * index, 3.0 - index, 0.5 * index),
            rotate_xyz=(3.0 * index, -7.0, 40.0 * index),
            scale=(0.25 + 0.05 * index,) * 3,
            brush_id="Default",
            key=index + 1,
        )
        for index in range(start, start + count)
    ]


class TestSyncInstancerPreview(omni.kit.test.AsyncTestCase):
    async def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        asset = pathlib.Path(self._temp_dir.name) / "blade.usda"
        asset.write_text(_ASSET_USDA, encoding="utf-8")
        self._asset = str(asset).replace("\\", "/")
        self._stage = Usd.Stage.CreateInMemory()
        self._stage.DefinePrim(_PROTOTYPE_ROOT, "Xform")
        self._layer = self._stage.GetRootLayer()
        self._session = self._stage.GetSessionLayer()

    async def tearDown(self):
        self._stage = None
        self._temp_dir.cleanup()

    def _blade_transforms(self, root: str) -> dict[str, Gf.Matrix4d]:
        """World transform of every blade mesh under ``root``, keyed by the name of the prim directly under it."""
        cache = UsdGeom.XformCache()
        found = {}
        for prim in Usd.PrimRange(self._stage.GetPrimAtPath(root)):
            if prim.IsA(UsdGeom.Mesh):
                key = prim.GetPath().GetPrefixes()[Sdf.Path(root).pathElementCount].name
                found[key] = cache.GetLocalToWorldTransform(prim)
        return found

    async def test_stand_in_draws_every_blade_where_the_loose_placement_drew_it(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 6))
        loose = self._blade_transforms(_CONTAINER_PATH)
        merge_loose_placements(self._layer, self._stage)

        # Act
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)

        # Assert
        shown = self._blade_transforms(str(preview_path_for(_INSTANCER_PATH)))
        self.assertEqual(len(state.ids), 6)
        self.assertEqual(len(shown), 6)
        for name, matrix in loose.items():
            stand_in = shown[f"e_{name[2:]}"]
            self.assertTrue(Gf.IsClose(stand_in, matrix, 1e-6), name)

    async def test_stand_in_hides_the_instancer_and_lives_only_in_the_given_layer(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 2))
        merge_loose_placements(self._layer, self._stage)

        # Act
        sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)

        # Assert
        instancer = UsdGeom.Imageable(self._stage.GetPrimAtPath(_INSTANCER_PATH))
        self.assertEqual(instancer.ComputeVisibility(), UsdGeom.Tokens.invisible)
        self.assertIsNone(self._layer.GetPrimAtPath(preview_path_for(_INSTANCER_PATH)))
        container = self._stage.GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertTrue(container.HasAttribute(IS_REMIX_SCATTER_ATTR))
        self.assertEqual(scene_scatter_cost(self._stage).placements, 2)

    async def test_a_sync_after_an_erase_removes_only_the_erased_blades(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 5))
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)
        container_path = preview_path_for(_INSTANCER_PATH)
        # A blade the sync leaves alone keeps whatever it holds, so a marker value shows it was not written again.
        kept = self._session.GetPrimAtPath(container_path.AppendChild("e_000000000000"))
        kept.attributes["xformOp:translate"].default = Gf.Vec3d(-1.0, -1.0, -1.0)
        eraser = InstancedEraser(self._layer)
        eraser.erase(Sdf.Path(_INSTANCER_PATH), np.array([1, 3]))
        eraser.flush()

        # Act
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state)

        # Assert - the stage is what the viewport draws; an erased blade is switched off there rather than deleted
        names = sorted(prim.GetName() for prim in self._stage.GetPrimAtPath(container_path).GetChildren())
        self.assertEqual(names, ["e_000000000000", "e_000000000002", "e_000000000004"])
        self.assertEqual(sorted(state.ids.tolist()), [0, 2, 4])
        self.assertEqual(kept.attributes["xformOp:translate"].default, Gf.Vec3d(-1.0, -1.0, -1.0))

    async def test_a_sync_after_an_erase_is_undone_shows_the_erased_blades_again(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 4))
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)
        eraser = InstancedEraser(self._layer)
        eraser.erase(Sdf.Path(_INSTANCER_PATH), np.array([1, 2]))
        eraser.flush()
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state)
        for edit in eraser.edits:
            edit.instance(self._layer)

        # Act
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state)

        # Assert
        container = self._stage.GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertEqual(len(container.GetChildren()), 4)
        self.assertEqual(sorted(state.ids.tolist()), [0, 1, 2, 3])

    async def test_a_sync_after_one_blade_changed_authors_only_that_blade(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 3))
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)
        container_path = preview_path_for(_INSTANCER_PATH)
        # A blade the sync leaves alone keeps a marker written over what it shows; one it authors again loses it.
        for name in ("e_000000000000", "e_000000000001", "e_000000000002"):
            spec = self._session.GetPrimAtPath(container_path.AppendChild(name))
            spec.attributes["xformOp:scale"].default = Gf.Vec3f(9.0, 9.0, 9.0)
        instancer = self._layer.GetPrimAtPath(_INSTANCER_PATH)
        scales = np.array(instancer.attributes["scales"].default)
        scales[1] = (2.0, 2.0, 2.0)
        instancer.attributes["scales"].default = Vt.Vec3fArray.FromNumpy(scales)

        # Act
        sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state)

        # Assert
        shown = {
            name: tuple(
                self._session.GetPrimAtPath(container_path.AppendChild(name)).attributes["xformOp:scale"].default
            )
            for name in ("e_000000000000", "e_000000000001", "e_000000000002")
        }
        self.assertEqual(
            shown,
            {"e_000000000000": (9.0, 9.0, 9.0), "e_000000000001": (2.0, 2.0, 2.0), "e_000000000002": (9.0, 9.0, 9.0)},
        )

    def _pace_every_sync(self) -> None:
        """Make a sync of any size answer to its deadline, as only one of thousands of entries does otherwise."""
        patcher = mock.patch.object(preview_module, "_PACE_ABOVE_ENTRIES", 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_a_sync_of_a_stroke_sized_change_authors_all_of_it_whatever_the_deadline(self):
        # Arrange - spread over updates, the stroke just merged would vanish and grow back at every stroke painted
        author_placements(self._layer, _records(self._asset, 5))
        merge_loose_placements(self._layer, self._stage)

        # Act
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, deadline=-1.0)

        # Assert
        self.assertTrue(state.complete)
        self.assertEqual(len(self._session.GetPrimAtPath(preview_path_for(_INSTANCER_PATH)).nameChildren), 5)

    async def test_resuming_a_sync_cut_short_finishes_it_without_reading_the_instancer_again(self):
        # Arrange - reading a large instancer costs more than an update may spend, so it is read once
        self._pace_every_sync()
        author_placements(self._layer, _records(self._asset, 5))
        loose = self._blade_transforms(_CONTAINER_PATH)
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, deadline=-1.0)

        # Act
        with mock.patch.object(preview_module, "_read_entries") as read_entries:
            resumes = 0
            while not state.complete:
                state = preview_module.resume_instancer_preview(self._session, _INSTANCER_PATH, state, deadline=-1.0)
                resumes += 1

        # Assert - one blade per resume, every blade where its placement stood, and the instancer never read
        read_entries.assert_not_called()
        shown = self._blade_transforms(str(preview_path_for(_INSTANCER_PATH)))
        self.assertEqual(resumes, 4)
        self.assertEqual(len(shown), 5)
        for name, matrix in loose.items():
            self.assertTrue(Gf.IsClose(shown[f"e_{name[2:]}"], matrix, 1e-6), name)

    async def test_a_sync_out_of_time_authors_one_blade_and_says_the_stand_in_is_not_complete(self):
        # Arrange - a deadline already behind the clock leaves a sync time for nothing but the progress it must make
        self._pace_every_sync()
        author_placements(self._layer, _records(self._asset, 5))
        merge_loose_placements(self._layer, self._stage)

        # Act
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, deadline=-1.0)

        # Assert
        container = self._session.GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertEqual(len(container.nameChildren), 1)
        self.assertEqual(len(state.ids), 1)
        self.assertFalse(state.complete)

    async def test_syncs_cut_short_by_their_deadline_end_up_showing_what_one_whole_sync_shows(self):
        # Arrange
        self._pace_every_sync()
        author_placements(self._layer, _records(self._asset, 5))
        loose = self._blade_transforms(_CONTAINER_PATH)
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, deadline=-1.0)

        # Act
        syncs = 1
        while not state.complete:
            state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state, deadline=-1.0)
            syncs += 1

        # Assert - one blade per sync, and every blade where its placement stood
        shown = self._blade_transforms(str(preview_path_for(_INSTANCER_PATH)))
        self.assertEqual(syncs, 5)
        self.assertEqual(len(shown), 5)
        for name, matrix in loose.items():
            self.assertTrue(Gf.IsClose(shown[f"e_{name[2:]}"], matrix, 1e-6), name)

    async def test_a_sync_cut_short_keeps_showing_a_changed_blade_as_it_was_until_its_turn_comes(self):
        # Arrange - every blade is shown, then two of them change and the next sync has time for one
        self._pace_every_sync()
        author_placements(self._layer, _records(self._asset, 3))
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)
        instancer = self._layer.GetPrimAtPath(_INSTANCER_PATH)
        scales = np.array(instancer.attributes["scales"].default)
        scales[0] = (2.0, 2.0, 2.0)
        scales[2] = (3.0, 3.0, 3.0)
        instancer.attributes["scales"].default = Vt.Vec3fArray.FromNumpy(scales)

        # Act
        partial = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state, deadline=-1.0)

        # Assert - all three are still drawn, and what is recorded as shown is what each one really shows
        container_path = preview_path_for(_INSTANCER_PATH)
        self.assertFalse(partial.complete)
        self.assertEqual(sorted(partial.ids.tolist()), [0, 1, 2])
        for entry_id, values in zip(partial.ids.tolist(), partial.values):
            spec = self._session.GetPrimAtPath(container_path.AppendChild(f"e_{entry_id:012x}"))
            self.assertEqual(tuple(spec.attributes["xformOp:scale"].default), tuple(np.float32(values[6:9])))

    async def test_a_sync_after_the_instancer_is_gone_removes_the_stand_in_and_the_hiding(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 3))
        merge_loose_placements(self._layer, self._stage)
        state = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)
        split_instancers(self._layer, [_INSTANCER_PATH])

        # Act
        result = sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH, state)

        # Assert
        self.assertIsNone(result)
        self.assertIsNone(self._session.GetPrimAtPath(preview_path_for(_INSTANCER_PATH)))
        self.assertIsNone(self._session.GetPrimAtPath(_INSTANCER_PATH))

    async def test_clear_leaves_an_instancer_visible_again(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 2))
        merge_loose_placements(self._layer, self._stage)
        sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)

        # Act
        clear_instancer_preview(self._session, _INSTANCER_PATH)

        # Assert
        instancer = UsdGeom.Imageable(self._stage.GetPrimAtPath(_INSTANCER_PATH))
        self.assertEqual(instancer.ComputeVisibility(), UsdGeom.Tokens.inherited)

    async def test_a_blade_of_the_stand_in_counts_as_instanced_scatter_and_names_its_instancer(self):
        # Arrange
        author_placements(self._layer, _records(self._asset, 2))
        merge_loose_placements(self._layer, self._stage)
        sync_instancer_preview(self._stage, self._session, _INSTANCER_PATH)
        blade = preview_path_for(_INSTANCER_PATH).AppendPath("e_000000000001/Blade")

        # Act
        inside = is_inside_instancer(self._stage.GetPrimAtPath(blade))
        named = instancers_of_selection(self._stage, [blade])

        # Assert
        self.assertTrue(inside)
        self.assertEqual(named, [Sdf.Path(_INSTANCER_PATH)])


class TestInstancerViewportPreview(omni.kit.test.AsyncTestCase):
    async def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        asset = pathlib.Path(self._temp_dir.name) / "blade.usda"
        asset.write_text(_ASSET_USDA, encoding="utf-8")
        self._asset = str(asset).replace("\\", "/")
        self._context = omni.usd.get_context()
        await self._context.new_stage_async()
        self._stage = self._context.get_stage()
        self._stage.DefinePrim(_PROTOTYPE_ROOT, "Xform")
        self._preview = InstancerViewportPreview("")

    async def tearDown(self):
        self._preview.destroy()
        self._preview = None
        await self._context.close_stage_async()
        self._stage = None
        self._temp_dir.cleanup()

    async def _updates(self, count: int = 3) -> None:
        for _ in range(count):
            await omni.kit.app.get_app().next_update_async()

    async def test_a_merge_shows_up_as_a_stand_in_on_the_next_update(self):
        # Arrange
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 4))

        # Act
        merge_loose_placements(layer, self._stage)
        await self._updates()

        # Assert
        container = self._stage.GetSessionLayer().GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertIsNotNone(container)
        self.assertEqual(len(container.nameChildren), 4)
        self.assertIn(Sdf.Path(_INSTANCER_PATH), self._preview.shown_instancers)

    async def test_a_stand_in_too_large_for_one_update_is_finished_over_the_updates_that_follow(self):
        # Arrange - a clock that is always past the budget leaves each update time for a single blade
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 4))
        ticks = iter(range(10**6))
        with (
            mock.patch.object(preview_module, "_clock", side_effect=lambda: float(next(ticks))),
            # Four blades stand in for the tens of thousands that are paced at all.
            mock.patch.object(preview_module, "_PACE_ABOVE_ENTRIES", 0),
        ):
            merge_loose_placements(layer, self._stage)
            await omni.kit.app.get_app().next_update_async()
            await omni.kit.app.get_app().next_update_async()
            container = self._stage.GetSessionLayer().GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
            after_first_updates = len(container.nameChildren)

            # Act
            await self._updates(6)

        # Assert
        self.assertLess(after_first_updates, 4)
        self.assertEqual(len(container.nameChildren), 4)

    async def test_a_resync_of_the_capture_meshes_leaves_stand_ins_that_are_already_right_alone(self):
        # Arrange - a marker written over a blade survives only if the blade is not authored again
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 3))
        merge_loose_placements(layer, self._stage)
        await self._updates()
        blade = preview_path_for(_INSTANCER_PATH).AppendChild("e_000000000001")
        self._stage.GetSessionLayer().GetPrimAtPath(blade).attributes["xformOp:scale"].default = Gf.Vec3f(9.0)

        # Act - what muting or adding a layer does: everything under the capture's meshes is composed again
        Sdf.CreatePrimInLayer(layer, "/RootNode/meshes").typeName = "Scope"
        await self._updates()

        # Assert
        spec = self._stage.GetSessionLayer().GetPrimAtPath(blade)
        self.assertEqual(tuple(spec.attributes["xformOp:scale"].default), (9.0, 9.0, 9.0))

    async def test_an_instancer_whose_stand_in_fails_does_not_keep_the_others_from_being_shown(self):
        # Arrange - two patches on one mesh; the stand-in of the one synced first cannot be built
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 2))
        other = [
            PlacementRecord(**{**vars(record), "container_path": f"{_PROTOTYPE_ROOT}/{CONTAINER_PREFIX}other"})
            for record in _records(self._asset, 2, start=10)
        ]
        author_placements(layer, other)
        real_sync = preview_module.sync_instancer_preview

        def failing_for_default(stage, session, path, *args, **kwargs):
            if str(path) == _INSTANCER_PATH:
                raise RuntimeError("cannot build this stand-in")
            return real_sync(stage, session, path, *args, **kwargs)

        with (
            mock.patch.object(preview_module, "sync_instancer_preview", side_effect=failing_for_default),
            # The failure is reported, which the test runner would otherwise count against the run.
            mock.patch.object(preview_module.carb, "log_error") as log_error,
        ):
            # Act
            merge_loose_placements(layer, self._stage)
            await self._updates()

        # Assert
        other_instancer = Sdf.Path(f"{_PROTOTYPE_ROOT}/{INSTANCER_PREFIX}other")
        self.assertIn(_INSTANCER_PATH, log_error.call_args.args[0])
        self.assertEqual(self._preview.shown_instancers, [other_instancer])
        self.assertEqual(
            len(self._stage.GetSessionLayer().GetPrimAtPath(preview_path_for(other_instancer)).nameChildren), 2
        )

    async def test_closing_the_stage_releases_it_from_a_cache_that_nothing_is_querying(self):
        # Arrange - a cache that was asked about the open stage holds it, and nothing will ask it anything again
        cache = MeshSurfaceCache(self._context.get_stage)
        cache.get(_PROTOTYPE_ROOT)
        held = cache._stage is not None

        # Act
        await self._context.close_stage_async()

        # Assert
        self.assertTrue(held)
        self.assertIsNone(cache._stage)
        self.assertIsNone(cache._subscription)
        cache.destroy()
        await self._context.new_stage_async()

    async def test_sync_now_shows_a_merge_at_once_instead_of_at_the_next_update(self):
        # Arrange
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 4))
        merge_loose_placements(layer, self._stage)

        # Act
        self._preview.sync_now([_INSTANCER_PATH])

        # Assert
        container = self._stage.GetSessionLayer().GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertIsNotNone(container)
        self.assertEqual(len(container.nameChildren), 4)
        self.assertIn(Sdf.Path(_INSTANCER_PATH), self._preview.shown_instancers)

    async def test_sync_now_of_an_instancer_that_is_not_due_leaves_its_stand_in_alone(self):
        # Arrange - a marker written over a blade survives only if the blade is not authored again
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 3))
        merge_loose_placements(layer, self._stage)
        await self._updates()
        blade = self._stage.GetSessionLayer().GetPrimAtPath(
            preview_path_for(_INSTANCER_PATH).AppendChild("e_000000000001")
        )
        Sdf.AttributeSpec(blade, "marker", Sdf.ValueTypeNames.Bool).default = True

        # Act
        self._preview.sync_now([_INSTANCER_PATH])

        # Assert
        self.assertIn("marker", blade.attributes)

    async def test_flush_instancer_previews_with_instancers_shows_them_at_once(self):
        # Arrange
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 2))
        merge_loose_placements(layer, self._stage)

        # Act
        flush_instancer_previews([Sdf.Path(_INSTANCER_PATH)])

        # Assert
        container = self._stage.GetSessionLayer().GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertEqual(len(container.nameChildren), 2)

    async def test_flush_instancer_previews_without_instancers_shows_everything_that_is_due(self):
        # Arrange
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 2))
        merge_loose_placements(layer, self._stage)

        # Act
        flush_instancer_previews()

        # Assert
        container = self._stage.GetSessionLayer().GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertEqual(len(container.nameChildren), 2)

    async def test_destroy_takes_the_stand_in_back_out_of_the_session_layer(self):
        # Arrange
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 2))
        merge_loose_placements(layer, self._stage)
        await self._updates()

        # Act
        self._preview.destroy()

        # Assert
        session = self._stage.GetSessionLayer()
        self.assertIsNone(session.GetPrimAtPath(preview_path_for(_INSTANCER_PATH)))
        self.assertIsNone(session.GetPrimAtPath(_INSTANCER_PATH))
        self._preview = InstancerViewportPreview("")

    async def test_opening_a_stage_with_instancers_builds_their_stand_ins(self):
        # Arrange
        layer = self._stage.GetRootLayer()
        author_placements(layer, _records(self._asset, 3))
        merge_loose_placements(layer, self._stage)
        saved = pathlib.Path(self._temp_dir.name) / "merged.usda"
        layer.Export(str(saved))

        # Act
        await self._context.open_stage_async(str(saved))
        await self._updates(5)

        # Assert
        stage = self._context.get_stage()
        container = stage.GetSessionLayer().GetPrimAtPath(preview_path_for(_INSTANCER_PATH))
        self.assertIsNotNone(container)
        self.assertEqual(len(container.nameChildren), 3)
        self.assertIsNone(Sdf.Layer.FindOrOpen(str(saved)).GetPrimAtPath(preview_path_for(_INSTANCER_PATH)))


__all__ = ["TestInstancerViewportPreview", "TestSyncInstancerPreview"]
