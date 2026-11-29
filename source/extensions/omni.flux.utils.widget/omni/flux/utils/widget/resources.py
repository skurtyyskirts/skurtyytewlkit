"""
* SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
from pathlib import Path

import carb.settings
import carb.tokens
import omni.kit.app

_USER_LAYOUTS_DIR_SETTING = "/exts/omni.flux.utils.widget/user_layouts_dir"


def _get_default_resources_ext() -> str | None:
    try:
        setting_name = "/exts/omni.flux.utils.widget/default_resources_ext"
        return carb.settings.get_settings().get(setting_name)  # type: ignore kit
    except RuntimeError:
        # Carb not initialized (e.g., during docs build)
        return None


def _get_extension_root(name: str) -> Path:
    """
    Get the extension root folder

    Args:
        name: the name of the extension

    Returns:
        The root folder of the given extension
    """
    ext_id = omni.kit.app.get_app().get_extension_manager().get_enabled_extension_id(name)
    return Path(omni.kit.app.get_app().get_extension_manager().get_extension_path(ext_id))


def get_icons(name: str, ext_name: str | None = None) -> str | None:
    """
    Get icon from a resource extension

    Args:
        name: the name of the icon to get (without the extension)
        ext_name: the name of the resource extension. If not specify,
            /exts/omni.flux.utils.widget/default_resources_ext setting will be used.

    Returns:
        Path of the icon
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return ""
    for icon in _get_extension_root(ext_name).joinpath("data", "icons").iterdir():
        if icon.stem == name:
            return str(icon)
    return ""


def get_image(name: str, ext_name: str | None = None) -> str | None:
    """
    Get image from a resource extension

    Args:
        name: the name of the image to get (without the extension)
        ext_name: the name of the resource extension. If not specify,
            /exts/omni.flux.utils.widget/default_resources_ext setting will be used.

    Returns:
        Path of the image
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return ""
    for image in _get_extension_root(ext_name).joinpath("data", "images").iterdir():
        if not image.is_dir() and image.stem == name:
            return str(image)
    return ""


def get_background_images(ext_name: str | None = None) -> list[str]:
    """
    Get background image from a resource extension

    Args:
        name: the name of the background image to get (without the extension)
        ext_name: the name of the resource extension. If not specify,
            /exts/omni.flux.utils.widget/default_resources_ext setting will be used.

    Returns:
        Path of the background image
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return []
    return [
        str(image)
        for image in _get_extension_root(ext_name).joinpath("data", "images", "background_images").iterdir()
        if not image.is_dir()
    ]


def get_fonts(name: str, ext_name: str | None = None) -> str | None:
    """
    Get font from a resource extension

    Args:
        name: the name of the font to get (without the extension)
        ext_name: the name of the resource extension. If not specify,
            /exts/omni.flux.utils.widget/default_resources_ext setting will be used.

    Returns:
        Path of the font
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return ""
    for font in _get_extension_root(ext_name).joinpath("data", "fonts").iterdir():
        if font.stem == name:
            return str(font)
    return ""


def get_test_data(name: str, ext_name: str | None = None) -> str | None:
    """
    Get test data from a resource extension

    Args:
        name: the name of the data to get (without the extension). Can be "hello.usd" or "hello/hello.usd"
        ext_name: the name of the resource extension. If not specify,
            /exts/omni.flux.utils.widget/default_resources_ext setting will be used.

    Returns:
        Path of test data
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return None
    root_path = _get_extension_root(ext_name).joinpath("data", "tests")
    for data in root_path.rglob("*"):
        if data == root_path.joinpath(name):
            return str(data)
    return None


def get_font_list(ext_name: str | None = None) -> dict[str, str]:
    """
    Get font list from a resource extension

    Args:
        ext_name: the name of the resource extension. If not specify,
            /exts/omni.flux.utils.widget/default_resources_ext setting will be used.

    Returns:
        Dictionary with the name of the font and the font path
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return {}
    return {font.stem: str(font) for font in _get_extension_root(ext_name).joinpath("data", "fonts").iterdir()}


def _get_user_layout(name: str) -> str | None:
    """
    Get the user's layout that replaces the shipped layout of the same name

    Args:
        name: the name of the layout (without the extension)

    Returns:
        Path of the user's layout, or None when the user has no readable layout with that name
    """
    try:
        layouts_dir = carb.settings.get_settings().get(_USER_LAYOUTS_DIR_SETTING)  # type: ignore kit
    except RuntimeError:
        # Carb not initialized (e.g., during docs build)
        return None
    if not layouts_dir:
        return None
    layout = Path(carb.tokens.get_tokens_interface().resolve(layouts_dir)).joinpath(f"{name}.json")
    if not layout.is_file():
        return None
    try:
        with open(layout, encoding="utf-8") as file:
            json.load(file)
    except (OSError, ValueError) as error:
        carb.log_warn(f"Using the shipped layout instead of {layout}, which cannot be read: {error}")
        return None
    return str(layout)


def get_quicklayout_config(name: str, ext_name: str | None = None) -> str | None:
    """
    Get QuickLayout layout JSON file path from a resource extension

    A readable layout file with the same name in the /exts/omni.flux.utils.widget/user_layouts_dir folder replaces the
    shipped layout.

    Args:
        name: the name of the layout to get (without the extension)
        ext_name: the name of the resource extension. Defaults to
            /exts/omni.flux.utils.widget/default_resources_ext setting.

    Returns:
        Path of the layout
    """
    user_layout = _get_user_layout(name)
    if user_layout:
        return user_layout
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return None
    for layout in _get_extension_root(ext_name).joinpath("data", "layouts").iterdir():
        if layout.stem == name:
            return str(layout)
    return None


def get_menubar_ignore_file(ext_name: str | None = None) -> str | None:
    """
    Get menubar ignore file path from a resource extension

    Args:
        ext_name: the name of the resource extension. Defaults to
            /exts/omni.flux.utils.widget/default_resources_ext setting.

    Returns:
        Path of the menubar ignore file
    """
    if ext_name is None:
        ext_name = _get_default_resources_ext()
    if ext_name is None:
        carb.log_warn("No resource extension found!")
        return None
    menubar_ignore_file = _get_extension_root(ext_name).joinpath("data", "layouts", "menubar_ignore")
    if menubar_ignore_file.exists():
        return str(menubar_ignore_file)
    return None
