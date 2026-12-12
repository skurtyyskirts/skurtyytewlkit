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

from __future__ import annotations

__all__ = [
    "asset_comparison_key",
    "asset_crate_supported",
    "asset_default_prim_name",
    "asset_in_project",
    "list_ingested_models",
    "normalize_asset_path",
    "read_asset_meters_per_unit",
    "read_asset_natural_extent",
    "read_asset_up_axis",
    "read_authored_asset_up_axis",
    "resolve_reference_asset_from_selection",
]

import math
import os
from pathlib import PurePosixPath

import carb
import omni.client
import omni.usd
from lightspeed.common import constants as common_constants
from lightspeed.trex.asset_replacements.core.shared import Setup as AssetReplacementsCore
from lightspeed.trex.asset_replacements.core.shared.data_models import (
    AssetType,
    DefaultAssetDirectory,
    GetAvailableAssetsQueryModel,
)
from omni.flux.utils.common.omni_url import OmniUrl
from pxr import Sdf, Usd, UsdGeom

from .settings import UpAxis

_LOG_PREFIX = "[lightspeed.trex.scatter.core]"
_USD_SUFFIXES = frozenset(suffix.lower() for suffix in common_constants.USD_EXTENSIONS)
# Asset paths already reported as authoring an unusable unit scale, so reading one on every stroke warns once.
_WARNED_UNIT_SCALES: set[str] = set()


def resolve_reference_asset_from_selection(usd_context: omni.usd.UsdContext) -> str | None:
    """Return the asset file referenced by the selected replacement, so it can be added to the brush.

    The first selected prim is walked up to the nearest prim carrying ``IsRemixRef`` (itself included) and the
    first file reference authored on any of that prim's specs is resolved against the layer that authored it.

    Args:
        usd_context: Context whose selection and stage are read.

    Returns:
        Absolute asset path with forward slashes, or None without a selection, a stage, a reference prim or a file
        reference (internal references are skipped).
    """
    selected_paths = usd_context.get_selection().get_selected_prim_paths()
    if not selected_paths:
        return None
    stage = usd_context.get_stage()
    if stage is None:
        return None
    reference_prim = _nearest_remix_ref_prim(stage.GetPrimAtPath(selected_paths[0]))
    if reference_prim is None:
        return None
    for spec in reference_prim.GetPrimStack():
        for reference in spec.referenceList.GetAddedOrExplicitItems():
            asset_path = reference.assetPath
            if not asset_path:
                continue
            layer = spec.layer
            absolute_path = asset_path if layer.anonymous else layer.ComputeAbsolutePath(asset_path)
            return absolute_path.replace("\\", "/")
    return None


def list_ingested_models(context_name: str) -> list[str]:
    """List the USD files in the project's ingested assets directory.

    Args:
        context_name: USD context whose project is inspected.

    Returns:
        USD file paths, or an empty list when no project is loaded or the directory cannot be listed.
    """
    try:
        response = AssetReplacementsCore(context_name).get_available_assets_with_data_model(
            DefaultAssetDirectory.INGESTED, GetAvailableAssetsQueryModel(asset_type=AssetType.MODELS)
        )
    except (ValueError, RuntimeError, OSError) as exc:
        carb.log_warn(f"[lightspeed.trex.scatter.core] Unable to list ingested models: {exc}")
        return []
    return [path for path in response.file_paths if PurePosixPath(path).suffix.lower() in _USD_SUFFIXES]


def normalize_asset_path(path: str) -> str:
    """Return an asset path trimmed and with forward slashes, as the brush stores it."""
    return str(path).strip().replace("\\", "/")


def asset_comparison_key(path: str) -> str:
    """Return the key that decides whether two asset paths mean the same file on this platform.

    Used wherever an asset has to be found again by path: adding to the palette, erasing by asset, and matching a
    placement back to the palette entry it was painted from.

    Args:
        path: Asset path in any form.

    Returns:
        The comparison key.
    """
    return os.path.normcase(os.path.normpath(normalize_asset_path(path)))


def asset_in_project(stage: Usd.Stage | None, path: str) -> bool:
    """Return whether an asset file belongs to the project a stage is open on.

    The project is the folder that holds the stage's root layer, without its dependencies sub-folder: the test
    ``AssetReplacementsCore.asset_is_in_project_dir`` applies when an asset is added. The brush palette is kept from
    one project to the next, and painting with an asset of another project authors a reference that leads out of
    the open one.

    Args:
        stage: Stage of the open project, or None when no stage is open.
        path: Absolute path or URL of the asset.

    Returns:
        True when the asset lies inside the project folder and outside its dependencies sub-folder. Also True
        without a stage, or with a root layer that was never saved: there is then no project to be outside of.
    """
    root_layer = stage.GetRootLayer() if stage is not None else None
    if root_layer is None or root_layer.anonymous:
        return True
    # Both locations go through the same key, and the folder is cut from the root layer's own, so that nothing but
    # the location itself can make the two differ.
    project_folder = _location_key(root_layer.identifier).rpartition("/")[0]
    asset = _location_key(path)
    inside = _inside_folder(asset, project_folder)
    if inside is not None:
        return inside
    # Outside as spelled, which a junction can make of a file that is inside: the project wizard links the project
    # folder into the game's mods folder, so the project can be opened through one spelling while the palette
    # stored the other, and the brush would then refuse every asset of its own project. Compared again where both
    # really are. The dependencies folder was already judged as spelled above; followed, it leads to the game's
    # folder, which on some layouts is where the project itself really is.
    real_folder, real_asset = _real_location(project_folder), _real_location(asset)
    if (real_folder, real_asset) == (project_folder, asset):
        return False
    return bool(_inside_folder(real_asset, real_folder))


def _inside_folder(asset: str, project_folder: str) -> bool | None:
    """Return whether a location key lies in a project folder, or None when it lies outside it altogether.

    False is the dependencies sub-folder. Compared a whole folder name at a time, so a project in ``C:/proj`` does
    not claim ``C:/proj2/rock.usd``.
    """
    if not asset.startswith(f"{project_folder}/"):
        return None
    return not asset.startswith(f"{project_folder}/{common_constants.REMIX_DEPENDENCIES_FOLDER.lower()}/")


def _real_location(location: str) -> str:
    """Return a location key with every junction and link in it followed.

    Returns:
        The key of where the file really is, or ``location`` itself when it is not a local file or cannot be read.
    """
    if "://" in location and not location.startswith("file:"):
        return location
    local = location[len("file:") :].lstrip("/") if location.startswith("file:") else location
    try:
        return os.path.realpath(local).replace("\\", "/").rstrip("/").lower()
    except (OSError, ValueError):
        return location


def read_authored_asset_up_axis(path: str) -> UpAxis | None:
    """Read the ``upAxis`` metadata a USD file actually authors, without composing it.

    Args:
        path: USD file path.

    Returns:
        The authored up axis, or None when the file cannot be opened or authors none. Callers that need a value
        should use :func:`read_asset_up_axis`; this variant exists so a file that says nothing can be told apart
        from one that says Y, which is what keeps the palette from reporting a mismatch against its own fallback.
    """
    layer = Sdf.Layer.FindOrOpen(path) if path else None
    if layer is None:
        return None
    pseudo_root = layer.pseudoRoot
    if not pseudo_root.HasInfo(UsdGeom.Tokens.upAxis):
        return None
    return UpAxis.Y if str(pseudo_root.GetInfo(UsdGeom.Tokens.upAxis)) == UsdGeom.Tokens.y else UpAxis.Z


def read_asset_up_axis(path: str) -> UpAxis:
    """Read the ``upAxis`` metadata of a USD file without composing it.

    Args:
        path: USD file path.

    Returns:
        The authored up axis; Y when the file cannot be opened or authors none, because that is what USD itself
        falls back to. Answering Z there would claim the asset already stands the way a Z-up stage does and skip the
        up-axis correction entirely, which lays the asset on its side with nothing to point at.
    """
    return read_authored_asset_up_axis(path) or UpAxis.Y


def read_asset_meters_per_unit(path: str) -> float:
    """Read the ``metersPerUnit`` metadata of a USD file without composing it.

    Args:
        path: USD file path.

    Returns:
        The authored unit scale; 1.0 when the file cannot be opened, authors none, or authors one that is not a
        positive finite number. The fallback is 1.0 rather than USD's own 0.01 so that a file declaring nothing is
        taken to already be in stage units, which makes the conversion a no-op instead of silently shrinking the
        asset a hundredfold. A palette entry only accepts a positive unit scale, so returning a broken one would make
        the asset impossible to add, and every stroke that measures it fail.
    """
    layer = Sdf.Layer.FindOrOpen(path) if path else None
    if layer is None:
        return 1.0
    pseudo_root = layer.pseudoRoot
    if not pseudo_root.HasInfo(UsdGeom.Tokens.metersPerUnit):
        return 1.0
    meters_per_unit = float(pseudo_root.GetInfo(UsdGeom.Tokens.metersPerUnit))
    if math.isfinite(meters_per_unit) and meters_per_unit > 0.0:
        return meters_per_unit
    if path not in _WARNED_UNIT_SCALES:
        _WARNED_UNIT_SCALES.add(path)
        carb.log_warn(f"{_LOG_PREFIX} '{path}' authors a metersPerUnit of {meters_per_unit}; using 1.0 instead")
    return 1.0


def read_asset_natural_extent(path: str) -> tuple[float, float, float]:
    """Measure how large a USD asset's default prim is along each axis, in the asset's own units.

    Transforms authored *below* the default prim are included, because ingestion bakes the source file's unit scale
    into a scale op on the wrapper prim it creates. The default prim's own transform is excluded, because a placement
    authors its whole ``xformOpOrder`` and so replaces anything the default prim declared for itself.

    Args:
        path: USD file path.

    Returns:
        The (x, y, z) extent, or zeros when the file is missing, unreadable, has no default prim, bounds nothing, or
        bounds something of no finite size.
    """
    # Checked before opening: composing a path that is not there logs an error for a case that is simply "the asset is
    # gone", which the palette already reports elsewhere.
    if not path or not OmniUrl(path).exists or not asset_crate_supported(path):
        return (0.0, 0.0, 0.0)
    try:
        stage = Usd.Stage.Open(path)
    except Exception as exc:  # noqa: BLE001 - a malformed asset must not take the palette down
        carb.log_warn(f"[lightspeed.trex.scatter.core] Cannot open '{path}' to measure it: {exc}")
        return (0.0, 0.0, 0.0)
    if stage is None:
        carb.log_warn(f"[lightspeed.trex.scatter.core] Cannot open '{path}' to measure it")
        return (0.0, 0.0, 0.0)
    default_prim = stage.GetDefaultPrim()
    if not default_prim:
        # Placements reference the asset without a prim path, so a file without a default prim composes to nothing.
        return (0.0, 0.0, 0.0)
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    aligned_range = bbox_cache.ComputeUntransformedBound(default_prim).ComputeAlignedRange()
    if aligned_range.IsEmpty():
        return (0.0, 0.0, 0.0)
    size = tuple(float(value) for value in aligned_range.GetSize())
    if not all(math.isfinite(value) for value in size):
        # Absolute Size scales a placement by the reciprocal of this height, so an infinite one scales it to nothing.
        carb.log_warn(f"{_LOG_PREFIX} '{path}' has no finite size; it is left unmeasured")
        return (0.0, 0.0, 0.0)
    return size


def asset_crate_supported(path: str) -> bool:
    """Return whether the USD crate version of ``path`` can be read by this Kit (true for non-crate files)."""
    if not path:
        return False
    return omni.usd.is_usd_crate_file_version_supported(path)


def asset_default_prim_name(path: str) -> str | None:
    """Return the default prim name of a USD file, or None when unset or the file cannot be opened."""
    layer = Sdf.Layer.FindOrOpen(path) if path else None
    if layer is None or not layer.HasDefaultPrim():
        return None
    return str(layer.defaultPrim) or None


def _location_key(url: str) -> str:
    """Return a file location in the form two of them are compared in: normalized, lower case, forward slashes."""
    return omni.client.normalize_url(str(url)).replace("\\", "/").rstrip("/").lower()


def _nearest_remix_ref_prim(prim: Usd.Prim) -> Usd.Prim | None:
    """Return ``prim`` or its nearest ancestor carrying the Remix reference marker, or None when there is none."""
    while prim and not prim.IsPseudoRoot():
        if prim.HasAttribute(common_constants.IS_REMIX_REF_ATTR):
            return prim
        prim = prim.GetParent()
    return None
