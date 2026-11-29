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

__all__ = ("TestResources",)

import tempfile
from pathlib import Path
from unittest.mock import patch

import carb.settings
import omni.kit.test

from omni.flux.utils.widget import resources

_LAYOUT_NAME = "stagecraft_default_layout"
_USER_LAYOUTS_DIR_SETTING = "/exts/omni.flux.utils.widget/user_layouts_dir"


class TestResources(omni.kit.test.AsyncTestCase):
    """Unit tests for the layout lookup of the resource helpers."""

    async def setUp(self):
        self._settings = carb.settings.get_settings()
        self._previous_layouts_dir = self._settings.get(_USER_LAYOUTS_DIR_SETTING)
        self._temp_dir = tempfile.TemporaryDirectory()
        root = Path(self._temp_dir.name)
        self._ext_root = root / "resources_ext"
        self._ext_root.joinpath("data", "layouts").mkdir(parents=True)
        self._shipped_layout = self._ext_root.joinpath("data", "layouts", f"{_LAYOUT_NAME}.json")
        self._shipped_layout.write_text("[]", encoding="utf-8")
        self._user_layouts_dir = root / "user_layouts"
        self._user_layouts_dir.mkdir()
        self._settings.set_string(_USER_LAYOUTS_DIR_SETTING, str(self._user_layouts_dir))

    async def tearDown(self):
        self._settings.set_string(_USER_LAYOUTS_DIR_SETTING, self._previous_layouts_dir or "")
        self._temp_dir.cleanup()

    async def test_get_quicklayout_config_user_layout_exists_returns_user_layout(self):
        # Arrange
        user_layout = self._user_layouts_dir / f"{_LAYOUT_NAME}.json"
        user_layout.write_text('[{"title": "Viewport", "visible": true}]', encoding="utf-8")

        # Act
        with patch.object(resources, "_get_extension_root", return_value=self._ext_root):
            result = resources.get_quicklayout_config(_LAYOUT_NAME, ext_name="resources_ext")

        # Assert
        self.assertEqual(Path(result), user_layout)

    async def test_get_quicklayout_config_user_layout_missing_returns_shipped_layout(self):
        # Arrange
        self._user_layouts_dir.joinpath("other_layout.json").write_text("[]", encoding="utf-8")

        # Act
        with patch.object(resources, "_get_extension_root", return_value=self._ext_root):
            result = resources.get_quicklayout_config(_LAYOUT_NAME, ext_name="resources_ext")

        # Assert
        self.assertEqual(Path(result), self._shipped_layout)

    async def test_get_quicklayout_config_user_layout_unreadable_returns_shipped_layout_and_warns(self):
        # Arrange
        self._user_layouts_dir.joinpath(f"{_LAYOUT_NAME}.json").write_text("{not json", encoding="utf-8")

        # Act
        with (
            patch.object(resources, "_get_extension_root", return_value=self._ext_root),
            patch.object(resources.carb, "log_warn") as log_warn,
        ):
            result = resources.get_quicklayout_config(_LAYOUT_NAME, ext_name="resources_ext")

        # Assert
        self.assertEqual(Path(result), self._shipped_layout)
        log_warn.assert_called_once()
