# -*- coding: utf-8 -*-
"""(Intentionally empty) — tests removed in the agentscope 2.0 migration.

This module used to test ``view_image``'s animated-WebP → APNG
auto-transcode:

* ``view_media._is_animated_webp``
* ``view_media._transcode_animated_webp_to_apng``
* ``view_media._to_url_form_block``
* ``view_image`` swapping an animated ``.webp`` for an ``.apng`` sibling
  before the image block left "Step 1".

That whole feature (together with the ``prompt=`` argument and the
fallback-vision-model delegation path) was dropped when
``src/qwenpaw/agents/tools/view_media.py`` was rewritten for the
agentscope 2.0 message API — none of those three helpers exist in the
module any more, and ``view_image`` no longer rewrites ``.webp`` inputs.

The current ``view_media`` still *accepts* ``.apng`` files (``.apng`` is
in ``_IMAGE_EXTENSIONS``) and still rejects streaming-platform URLs, but
it does not perform the WebP→APNG transcode these tests exercised.  With
the feature gone the tests could only fail (AttributeError on the missing
helpers), so they were deleted rather than rewritten — there is no
surviving behaviour here left to assert against.

Kept as a stub (instead of removing the file) so the historical test
path still resolves for anyone running the pre-migration pytest command.
"""

from __future__ import annotations
