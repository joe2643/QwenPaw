# -*- coding: utf-8 -*-
"""Grok Video Tool Plugin Entry Point.

Registers ``generate_video_grok`` into the Agent's toolkit.

Default model: ``grok-imagine-video-1.5`` (July 2026+ full modalities):

* text-to-video
* image-to-video (``image_url``)
* reference-to-video (``reference_image_urls`` + optional ``voice_id``)
"""

import importlib.util
import logging
import os

from qwenpaw.plugins.api import PluginApi

logger = logging.getLogger(__name__)

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))


def _load_tool_module():
    tool_path = os.path.join(_PLUGIN_DIR, "grok_video_tool.py")
    spec = importlib.util.spec_from_file_location(
        "grok_video_tool",
        tool_path,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GrokVideoToolPlugin:
    """Grok Video Tool Plugin."""

    def register(self, api: PluginApi):
        tool = _load_tool_module()

        api.register_tool(
            tool_name="generate_video_grok",
            tool_func=tool.generate_video_grok,
            description=(
                "Generate a short video with xAI Grok Imagine "
                "(default model grok-imagine-video-1.5). "
                "Modes: text-to-video (prompt only); image-to-video "
                "(pass image_url as first frame); reference-to-video "
                "(pass reference_image_urls and optional voice_id). "
                "1080p supported for T2V/I2V on 1.5; ref2v max 720p. "
                "Duration 1-15s. Typically takes several minutes."
            ),
            icon="🎬",
        )


plugin = GrokVideoToolPlugin()
