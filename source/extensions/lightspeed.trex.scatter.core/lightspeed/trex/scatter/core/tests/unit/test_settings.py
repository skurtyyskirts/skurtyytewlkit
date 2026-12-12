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

__all__ = [
    "TestAssetsCarbPersistence",
    "TestPrimBudgetStatus",
    "TestScatterAssetEntry",
    "TestScatterBrushSettings",
]

import json
from unittest import mock

import omni.kit.test
from lightspeed.trex.scatter.core import constants as constants_module
from lightspeed.trex.scatter.core import settings as settings_module
from pydantic import ValidationError


def _make_settings_interface(initial: dict[str, str] | None = None) -> tuple[mock.MagicMock, dict[str, str]]:
    """Build a carb settings stand-in backed by a plain dictionary."""
    store: dict[str, str] = dict(initial or {})
    interface = mock.MagicMock()

    def _set(path: str, value: str) -> None:
        store[path] = value

    interface.set.side_effect = _set
    interface.get.side_effect = store.get
    return interface, store


class TestScatterBrushSettings(omni.kit.test.AsyncTestCase):
    async def test_init_without_arguments_uses_contract_defaults(self):
        # Arrange
        expected = {
            "preset_name": "Default",
            "radius": 50.0,
            "falloff": settings_module.Falloff.SMOOTH,
            "density": 8.0,
            "strength": 1.0,
            "stamp_spacing": 25.0,
            "padding": 10.0,
            "vertical_offset": 0.0,
            "conform_to_surface": False,
            "align_to_stroke": False,
            "rotation_x_min": 0.0,
            "rotation_x_max": 0.0,
            "rotation_y_min": 0.0,
            "rotation_y_max": 0.0,
            "rotation_z_min": 0.0,
            "rotation_z_max": 360.0,
            "scale_enabled": True,
            "scale_uniform": True,
            "scale_min": 0.8,
            "scale_max": 1.2,
            "scale_x_min": 0.8,
            "scale_x_max": 1.2,
            "scale_y_min": 0.8,
            "scale_y_max": 1.2,
            "scale_z_min": 0.8,
            "scale_z_max": 1.2,
            "scale_bias": 0.0,
            "scale_weight": 1.0,
            "seed": 0,
            "randomize_seed": True,
            "apply_to": settings_module.ApplyTo.SELECTED,
            "target_mode": settings_module.TargetMode.HIT_SURFACE,
            "anchor_prototype_path": "",
            "erase_scope": settings_module.EraseScope.ALL_SCATTERED,
            "flood_max_instances": 300,
            "prim_budget": 10000,
            "scene_prim_limit": 250000,
            "assign_textures": True,
        }

        # Act
        settings = settings_module.ScatterBrushSettings()

        # Assert
        self.assertEqual({name: getattr(settings, name) for name in expected}, expected)

    async def test_init_with_radius_out_of_range_raises_validation_error(self):
        for radius in (0.5, 10001.0):
            with self.subTest(title=f"radius={radius}"):
                # Arrange
                kwargs = {"radius": radius}

                # Act / Assert
                with self.assertRaises(ValidationError):
                    settings_module.ScatterBrushSettings(**kwargs)

    async def test_init_with_min_greater_than_max_raises_validation_error(self):
        # Arrange
        kwargs = {"scale_min": 2.0, "scale_max": 1.0}

        # Act / Assert
        with self.assertRaises(ValidationError):
            settings_module.ScatterBrushSettings(**kwargs)

    async def test_assign_min_greater_than_max_raises_validation_error(self):
        # Arrange
        settings = settings_module.ScatterBrushSettings(rotation_z_min=10.0, rotation_z_max=20.0)

        # Act / Assert
        with self.assertRaises(ValidationError):
            settings.rotation_z_min = 30.0

    async def test_from_json_dict_with_to_json_dict_output_round_trips(self):
        # Arrange
        original = settings_module.ScatterBrushSettings(
            preset_name="Grass",
            radius=75.0,
            falloff=settings_module.Falloff.LINEAR,
            density=3.5,
            rotation_z_max=180.0,
            apply_to=settings_module.ApplyTo.SELECTED,
            erase_scope=settings_module.EraseScope.BRUSH_ASSETS,
            seed=42,
        )
        data = original.to_json_dict()

        # Act
        restored = settings_module.ScatterBrushSettings.from_json_dict(data)

        # Assert
        self.assertEqual(restored, original)
        self.assertEqual(data["falloff"], "LINEAR")
        self.assertEqual(data["apply_to"], "SELECTED")

    async def test_from_json_dict_with_unknown_keys_ignores_them_and_fills_defaults(self):
        # Arrange
        data = {"radius": 12.0, "bogus_key": 1, "another": "value"}

        # Act
        settings = settings_module.ScatterBrushSettings.from_json_dict(data)

        # Assert
        self.assertEqual(settings.radius, 12.0)
        self.assertEqual(settings.density, 8.0)
        self.assertEqual(settings.preset_name, "Default")
        self.assertFalse(hasattr(settings, "bogus_key"))

    async def test_from_json_dict_saved_before_painting_on_the_selection_adopts_the_new_defaults_once(self):
        # Settings persist between sessions, so without this a brush used before Apply To defaulted to Selected kept
        # painting on whatever was under the cursor, ignoring the selected ground.
        # Arrange
        data = {"radius": 500.0, "apply_to": "ALL", "conform_to_surface": True}

        # Act
        settings = settings_module.ScatterBrushSettings.from_json_dict(data)

        # Assert
        self.assertEqual(
            (settings.apply_to, settings.conform_to_surface, settings.radius),
            (settings_module.ApplyTo.SELECTED, False, 500.0),
        )

    async def test_from_json_dict_saved_at_the_current_version_keeps_apply_to_all(self):
        # Arrange - a brush switched to All after the new defaults arrived must stay on All
        data = settings_module.ScatterBrushSettings(
            apply_to=settings_module.ApplyTo.ALL, conform_to_surface=True
        ).to_json_dict()

        # Act
        settings = settings_module.ScatterBrushSettings.from_json_dict(data)

        # Assert
        self.assertEqual((settings.apply_to, settings.conform_to_surface), (settings_module.ApplyTo.ALL, True))

    async def test_from_json_dict_with_an_unreadable_settings_version_reads_the_data_as_saved_before_versioning(self):
        # A preset edited by hand can hold any of these, and loading one must not raise past the preset handlers.
        for version in ("abc", None, [2], float("inf")):
            with self.subTest(version=version):
                # Arrange
                data = {"settings_version": version, "radius": 80.0, "apply_to": "ALL"}

                # Act
                settings = settings_module.ScatterBrushSettings.from_json_dict(data)

                # Assert
                self.assertEqual(
                    (settings.radius, settings.apply_to, settings.settings_version),
                    (80.0, settings_module.ApplyTo.SELECTED, settings_module.SETTINGS_VERSION),
                )

    async def test_init_with_apply_to_all_keeps_it_without_a_settings_version(self):
        # Arrange - only data read back from disk is brought forward; settings built in code are taken as given
        apply_to = settings_module.ApplyTo.ALL

        # Act
        settings = settings_module.ScatterBrushSettings(apply_to=apply_to)

        # Assert
        self.assertEqual(settings.apply_to, apply_to)

    async def test_slug_sanitizes_preset_name_for_each_input(self):
        cases = [
            ("My Grass!", "my_grass"),
            ("", "default"),
            ("1x", "p_1x"),
            ("Rocks - Large", "rocks_large"),
        ]
        for preset_name, expected in cases:
            with self.subTest(title=f"preset_name={preset_name!r}"):
                # Arrange
                settings = settings_module.ScatterBrushSettings(preset_name=preset_name)

                # Act
                result = settings.slug()

                # Assert
                self.assertEqual(result, expected)

    async def test_save_to_carb_writes_json_to_brush_settings_path(self):
        # Arrange
        interface, store = _make_settings_interface()
        settings = settings_module.ScatterBrushSettings(radius=99.0)

        # Act
        settings.save_to_carb(interface)

        # Assert
        interface.set.assert_called_once()
        self.assertEqual(json.loads(store[constants_module.BRUSH_SETTINGS_PATH]), settings.to_json_dict())

    async def test_load_from_carb_after_save_to_carb_round_trips(self):
        # Arrange
        interface, _ = _make_settings_interface()
        original = settings_module.ScatterBrushSettings(radius=99.0, density=2.0, preset_name="Round Trip")
        original.save_to_carb(interface)

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual(loaded, original)

    async def test_load_from_carb_with_invalid_json_returns_defaults(self):
        # Arrange
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: "{not valid json"})

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual(loaded, settings_module.ScatterBrushSettings())

    async def test_load_from_carb_with_out_of_range_value_returns_defaults(self):
        # Arrange
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps({"radius": -1})})

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual(loaded.radius, 50.0)

    async def test_load_from_carb_with_one_out_of_range_value_keeps_every_other_setting(self):
        # Arrange
        persisted = {"radius": -1, "density": 2.0, "preset_name": "Rocks"}
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps(persisted)})

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual((loaded.radius, loaded.density, loaded.preset_name), (50.0, 2.0, "Rocks"))

    async def test_load_from_carb_with_an_inverted_range_resets_only_that_range(self):
        # Arrange - the model reports an inverted pair as a whole, without naming either end
        persisted = {"size_min": 30.0, "size_max": 20.0, "radius": 80.0}
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps(persisted)})

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual((loaded.size_min, loaded.size_max, loaded.radius), (10.0, 15.0, 80.0))

    async def test_load_from_carb_with_a_dropped_end_that_inverts_its_range_resets_the_whole_range(self):
        # Arrange - size_max is invalid on its own, and its default would sit below the persisted size_min
        persisted = {"size_min": 30.0, "size_max": -1.0, "radius": 80.0}
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps(persisted)})

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual((loaded.size_min, loaded.size_max, loaded.radius), (10.0, 15.0, 80.0))

    async def test_load_from_carb_with_an_invalid_value_logs_the_setting_it_reset(self):
        # Arrange
        persisted = {"radius": -1, "density": 2.0}
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps(persisted)})

        with mock.patch.object(settings_module.carb, "log_warn") as log_warn:
            # Act
            settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        log_warn.assert_called_once()
        self.assertIn("radius", log_warn.call_args.args[0])
        self.assertNotIn("density", log_warn.call_args.args[0])

    async def test_load_from_carb_with_a_non_object_value_returns_defaults(self):
        # Arrange
        interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps([1, 2, 3])})

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual(loaded, settings_module.ScatterBrushSettings())

    async def test_load_from_carb_with_an_unreadable_settings_version_keeps_every_other_setting(self):
        # The version is read before validation, so it must not raise out of loading the settings at startup.
        for version in ("abc", None, [2], float("inf")):
            with self.subTest(version=version):
                # Arrange
                persisted = {"settings_version": version, "radius": 80.0, "apply_to": "ALL"}
                interface, _ = _make_settings_interface({constants_module.BRUSH_SETTINGS_PATH: json.dumps(persisted)})

                # Act
                loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

                # Assert - read as data from before versioning, which adopts Apply To Selected once
                self.assertEqual(loaded.radius, 80.0)
                self.assertEqual(loaded.apply_to, settings_module.ApplyTo.SELECTED)
                self.assertEqual(loaded.settings_version, settings_module.SETTINGS_VERSION)

    async def test_load_from_carb_with_missing_value_returns_defaults(self):
        # Arrange
        interface, _ = _make_settings_interface()

        # Act
        loaded = settings_module.ScatterBrushSettings.load_from_carb(interface)

        # Assert
        self.assertEqual(loaded, settings_module.ScatterBrushSettings())

    async def test_from_json_dict_without_scale_mode_defaults_to_absolute_size(self):
        # Arrange - settings persisted before the mode existed must still load.
        blob = {"preset_name": "Grass", "radius": 40.0, "scale_min": 0.8, "scale_max": 1.2}

        # Act
        loaded = settings_module.ScatterBrushSettings.from_json_dict(blob)

        # Assert
        self.assertEqual(loaded.scale_mode, settings_module.ScaleMode.ABSOLUTE_SIZE)
        self.assertEqual(loaded.radius, 40.0)

    async def test_init_without_arguments_leaves_every_base_rotation_at_zero(self):
        # Act
        settings = settings_module.ScatterBrushSettings()

        # Assert
        self.assertEqual(
            (settings.base_rotation_x, settings.base_rotation_y, settings.base_rotation_z), (0.0, 0.0, 0.0)
        )

    async def test_init_without_arguments_keeps_candidates_at_every_surface_angle(self):
        # Act
        settings = settings_module.ScatterBrushSettings()

        # Assert
        self.assertEqual(settings.max_surface_angle, 180.0)

    async def test_init_with_base_rotation_at_either_bound_is_accepted(self):
        for field in ("base_rotation_x", "base_rotation_y", "base_rotation_z"):
            for value in (-180.0, 180.0):
                with self.subTest(title=f"{field}={value}"):
                    # Act
                    settings = settings_module.ScatterBrushSettings(**{field: value})

                    # Assert
                    self.assertEqual(getattr(settings, field), value)

    async def test_init_with_base_rotation_out_of_range_raises_validation_error(self):
        for field in ("base_rotation_x", "base_rotation_y", "base_rotation_z"):
            for value in (-180.5, 180.5):
                with self.subTest(title=f"{field}={value}"):
                    # Arrange
                    kwargs = {field: value}

                    # Act / Assert
                    with self.assertRaises(ValidationError):
                        settings_module.ScatterBrushSettings(**kwargs)

    async def test_init_with_max_surface_angle_out_of_range_raises_validation_error(self):
        for value in (-1.0, 180.5):
            with self.subTest(title=f"max_surface_angle={value}"):
                # Arrange
                kwargs = {"max_surface_angle": value}

                # Act / Assert
                with self.assertRaises(ValidationError):
                    settings_module.ScatterBrushSettings(**kwargs)

    async def test_reappliable_fields_include_every_base_rotation(self):
        # Arrange
        base_rotations = {"base_rotation_x", "base_rotation_y", "base_rotation_z"}

        # Act
        missing = base_rotations - settings_module.REAPPLIABLE_FIELDS

        # Assert
        self.assertEqual(missing, set())

    async def test_reappliable_fields_exclude_max_surface_angle(self):
        # Arrange - it decides where a stamp lands, which depends on a mouse path that is not recorded
        field = "max_surface_angle"

        # Act
        reappliable = field in settings_module.REAPPLIABLE_FIELDS

        # Assert
        self.assertFalse(reappliable)


class TestScatterAssetEntry(omni.kit.test.AsyncTestCase):
    async def test_init_with_path_only_uses_defaults(self):
        # Arrange
        path = "C:/project/assets/ingested/rock.usd"

        # Act
        entry = settings_module.ScatterAssetEntry(path=path)

        # Assert
        self.assertEqual(
            (entry.path, entry.enabled, entry.weight, entry.up_axis),
            (path, True, 1.0, settings_module.UpAxis.Z),
        )

    async def test_init_with_weight_out_of_range_raises_validation_error(self):
        for weight in (-0.1, 100.5):
            with self.subTest(title=f"weight={weight}"):
                # Arrange
                kwargs = {"path": "rock.usd", "weight": weight}

                # Act / Assert
                with self.assertRaises(ValidationError):
                    settings_module.ScatterAssetEntry(**kwargs)

    async def test_init_with_empty_path_raises_validation_error(self):
        # Arrange
        kwargs = {"path": ""}

        # Act / Assert
        with self.assertRaises(ValidationError):
            settings_module.ScatterAssetEntry(**kwargs)


class TestAssetsCarbPersistence(omni.kit.test.AsyncTestCase):
    async def test_load_assets_from_carb_after_save_assets_to_carb_round_trips(self):
        # Arrange
        interface, _ = _make_settings_interface()
        assets = [
            settings_module.ScatterAssetEntry(path="rock.usd", weight=2.0, up_axis=settings_module.UpAxis.Y),
            settings_module.ScatterAssetEntry(path="grass.usd", enabled=False),
        ]
        settings_module.save_assets_to_carb(assets, interface)

        # Act
        loaded = settings_module.load_assets_from_carb(interface)

        # Assert
        self.assertEqual(loaded, assets)

    async def test_asset_entry_dump_excludes_the_resolved_texture_set(self):
        # The set holds absolute texture paths of one project, so persisting it would leak them into the next one.
        # Arrange
        entry = settings_module.ScatterAssetEntry(path="rock.usd")
        entry.textures = settings_module.ScatterTextureSet(source_hash="abc")

        # Act
        dumped = entry.model_dump(mode="json")

        # Assert
        self.assertNotIn("textures", dumped)

    async def test_asset_entry_persists_a_hand_picked_texture_source(self):
        # Arrange
        entry = settings_module.ScatterAssetEntry(path="rock.usd", texture_source="rock.a.rtex.dds")

        # Act
        dumped = entry.model_dump(mode="json")

        # Assert
        self.assertEqual(dumped["texture_source"], "rock.a.rtex.dds")

    async def test_asset_entry_persists_the_hash_its_measurement_was_taken_at(self):
        # Arrange - without it a later session cannot tell that the asset was ingested again since it was measured
        entry = settings_module.ScatterAssetEntry(
            path="rock.usd", natural_extent=(1.0, 2.0, 3.0), measured_hash="0123abcd"
        )

        # Act
        dumped = entry.model_dump(mode="json")

        # Assert
        self.assertEqual(dumped["measured_hash"], "0123abcd")

    async def test_asset_entry_from_an_older_persisted_blob_defaults_the_texture_and_measurement_fields(self):
        # Arrange
        blob = {"path": "rock.usd", "enabled": True, "weight": 1.0, "up_axis": "Z"}

        # Act
        entry = settings_module.ScatterAssetEntry.model_validate(blob)

        # Assert
        self.assertIsNone(entry.textures)
        self.assertEqual(entry.texture_source, "")
        self.assertEqual(entry.meters_per_unit, 1.0)
        self.assertEqual(entry.natural_extent, (0.0, 0.0, 0.0))

    async def test_natural_height_returns_the_extent_component_of_the_entrys_up_axis(self):
        cases = [(settings_module.UpAxis.Y, 2.0), (settings_module.UpAxis.Z, 3.0)]
        for up_axis, expected in cases:
            with self.subTest(up_axis=up_axis):
                # Arrange
                entry = settings_module.ScatterAssetEntry(
                    path="rock.usd", up_axis=up_axis, natural_extent=(1.0, 2.0, 3.0)
                )

                # Act
                height = entry.natural_height

                # Assert
                self.assertEqual(height, expected)

    async def test_natural_height_without_a_measurement_returns_zero(self):
        # Arrange
        entry = settings_module.ScatterAssetEntry(path="rock.usd")

        # Act
        height = entry.natural_height

        # Assert
        self.assertEqual(height, 0.0)

    async def test_texture_set_is_frozen(self):
        # A palette read hands out shallow copies, so a mutable set would be shared by every copy and every stroke.
        # Arrange
        texture_set = settings_module.ScatterTextureSet(source_hash="abc")

        # Act / Assert
        with self.assertRaises(ValidationError):
            texture_set.source_hash = "changed"

    async def test_material_override_is_frozen(self):
        # Arrange
        override = settings_module.ScatterMaterialOverride(shader_rel_path="XForms/Looks/rock/Shader")

        # Act / Assert
        with self.assertRaises(ValidationError):
            override.shader_rel_path = "changed"

    async def test_save_assets_to_carb_writes_json_list_to_assets_path(self):
        # Arrange
        interface, store = _make_settings_interface()
        assets = [settings_module.ScatterAssetEntry(path="rock.usd")]

        # Act
        settings_module.save_assets_to_carb(assets, interface)

        # Assert
        self.assertEqual(
            json.loads(store[constants_module.ASSETS_SETTING_PATH]),
            [
                {
                    "path": "rock.usd",
                    "enabled": True,
                    "weight": 1.0,
                    "up_axis": "Z",
                    "meters_per_unit": 1.0,
                    "natural_extent": [0.0, 0.0, 0.0],
                    "measured_hash": "",
                    "texture_source": "",
                }
            ],
        )

    async def test_load_assets_from_carb_with_invalid_json_returns_empty_list(self):
        # Arrange
        interface, _ = _make_settings_interface({constants_module.ASSETS_SETTING_PATH: "[not valid json"})

        # Act
        loaded = settings_module.load_assets_from_carb(interface)

        # Assert
        self.assertEqual(loaded, [])

    async def test_load_assets_from_carb_with_invalid_entry_returns_empty_list(self):
        # Arrange
        interface, _ = _make_settings_interface({constants_module.ASSETS_SETTING_PATH: json.dumps([{"weight": 1}])})

        # Act
        loaded = settings_module.load_assets_from_carb(interface)

        # Assert
        self.assertEqual(loaded, [])

    async def test_load_assets_from_carb_with_one_invalid_entry_keeps_the_valid_ones(self):
        # Arrange - the palette is written back as soon as it changes, so dropping it whole would lose it for good
        persisted = [
            {"path": "C:/assets/rock.usd"},
            {"weight": 1},
            {"path": "C:/assets/grass.usd", "meters_per_unit": 0.0},
            {"path": "C:/assets/pebble.usd", "weight": 2.0},
        ]
        interface, _ = _make_settings_interface({constants_module.ASSETS_SETTING_PATH: json.dumps(persisted)})

        # Act
        loaded = settings_module.load_assets_from_carb(interface)

        # Assert
        self.assertEqual([entry.path for entry in loaded], ["C:/assets/rock.usd", "C:/assets/pebble.usd"])

    async def test_load_assets_from_carb_with_invalid_entries_logs_which_ones_were_dropped(self):
        # Arrange
        persisted = [{"path": "C:/assets/rock.usd"}, {"weight": 1}, {"path": "C:/assets/grass.usd", "weight": -1}]
        interface, _ = _make_settings_interface({constants_module.ASSETS_SETTING_PATH: json.dumps(persisted)})

        with mock.patch.object(settings_module.carb, "log_warn") as log_warn:
            # Act
            settings_module.load_assets_from_carb(interface)

        # Assert
        log_warn.assert_called_once()
        message = log_warn.call_args.args[0]
        self.assertIn("entry 1", message)
        self.assertIn("C:/assets/grass.usd", message)
        self.assertNotIn("C:/assets/rock.usd", message)

    async def test_load_assets_from_carb_with_missing_value_returns_empty_list(self):
        # Arrange
        interface, _ = _make_settings_interface()

        # Act
        loaded = settings_module.load_assets_from_carb(interface)

        # Assert
        self.assertEqual(loaded, [])


class TestPrimBudgetStatus(omni.kit.test.AsyncTestCase):
    async def test_prim_budget_status_with_total_below_budget_returns_ok(self):
        # Arrange
        budget = 10000

        # Act
        status = settings_module.prim_budget_status(9999, budget)

        # Assert
        self.assertEqual(status, settings_module.PrimBudgetStatus.OK)

    async def test_prim_budget_status_with_total_at_budget_returns_warning(self):
        # Arrange
        budget = 10000

        # Act
        status = settings_module.prim_budget_status(budget, budget)

        # Assert
        self.assertEqual(status, settings_module.PrimBudgetStatus.WARNING)

    async def test_prim_budget_status_with_total_at_alert_multiple_returns_alert(self):
        # Arrange
        budget = 10000

        # Act
        status = settings_module.prim_budget_status(budget * settings_module.ALERT_BUDGET_MULTIPLE, budget)

        # Assert
        self.assertEqual(status, settings_module.PrimBudgetStatus.ALERT)

    async def test_prim_budget_status_with_zero_total_returns_ok(self):
        # Arrange
        budget = 10000

        # Act
        status = settings_module.prim_budget_status(0, budget)

        # Assert
        self.assertEqual(status, settings_module.PrimBudgetStatus.OK)

    async def test_prim_budget_status_with_non_positive_budget_returns_ok(self):
        # Arrange
        total = 1_000_000

        # Act
        status = settings_module.prim_budget_status(total, 0)

        # Assert
        self.assertEqual(status, settings_module.PrimBudgetStatus.OK)

    async def test_scene_prim_room_with_scene_below_its_limit_returns_what_is_left(self):
        # Arrange
        limit = 250000

        # Act
        room = settings_module.scene_prim_room(240000, limit)

        # Assert
        self.assertEqual(room, 10000)

    async def test_scene_prim_room_with_scene_at_or_past_its_limit_returns_zero(self):
        for rendered in (250000, 900000):
            with self.subTest(title=f"rendered={rendered}"):
                # Arrange
                limit = 250000

                # Act
                room = settings_module.scene_prim_room(rendered, limit)

                # Assert
                self.assertEqual(room, 0)

    async def test_scene_prim_status_follows_how_full_the_scene_is(self):
        statuses = settings_module.PrimBudgetStatus
        for rendered, expected in (
            (0, statuses.OK),
            (799, statuses.OK),
            (800, statuses.WARNING),
            (1000, statuses.ALERT),
        ):
            with self.subTest(title=f"rendered={rendered}"):
                # Arrange
                limit = 1000

                # Act
                status = settings_module.scene_prim_status(rendered, limit)

                # Assert
                self.assertEqual(status, expected)

    async def test_init_with_scene_prim_limit_past_one_million_raises_validation_error(self):
        # Arrange
        kwargs = {"scene_prim_limit": 1_000_001}

        # Act / Assert
        with self.assertRaises(ValidationError):
            settings_module.ScatterBrushSettings(**kwargs)
