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

__all__ = ["ScatterCoreExtension"]

import carb
import omni.ext
import omni.kit.commands
import omni.usd

from . import commands as _commands
from .controller import destroy_scatter_brush_controller, get_scatter_brush_controller
from .geometry import release_mesh_caches
from .preview import InstancerViewportPreview
from .targets import reset_instance_index


class ScatterCoreExtension(omni.ext.IExt):
    """Registers the scatter commands, owns the brush controller singleton and the viewport stand-in of instanced
    scatter in the StageCraft context, and releases a closing stage from everything the brush read from it."""

    def on_startup(self, ext_id: str):
        carb.log_info("[lightspeed.trex.scatter.core] Startup")
        omni.kit.commands.register_all_commands_in_module(_commands)
        get_scatter_brush_controller()
        # The StageCraft context is the default one, which is where the toolkit viewport paints and shows scatter.
        self._preview = InstancerViewportPreview("")
        context = omni.usd.get_context("")
        self._stage_event_sub = (
            None
            if context is None
            else context.get_stage_event_stream().create_subscription_to_pop(
                self._on_stage_event, name="ScatterCoreStageRelease"
            )
        )

    def on_shutdown(self):
        carb.log_info("[lightspeed.trex.scatter.core] Shutdown")
        self._stage_event_sub = None
        if self._preview is not None:
            self._preview.destroy()
            self._preview = None
        destroy_scatter_brush_controller()
        reset_instance_index()
        omni.kit.commands.unregister_module_commands(_commands)

    def _on_stage_event(self, event) -> None:
        """Let go of a stage that is closing.

        The mesh caches and the index of instances each hold the stage they last read, with a listener on it, until
        they are next asked something. With the brush switched off nothing asks, so a closed project stayed in
        memory, whole, beside the one opened after it. Both events are followed because a query that arrives while
        the stage is closing attaches to it again.
        """
        if event.type in (int(omni.usd.StageEventType.CLOSING), int(omni.usd.StageEventType.CLOSED)):
            release_mesh_caches()
            reset_instance_index()
