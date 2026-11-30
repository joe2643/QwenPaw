# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Composition fallback for generated-video Elements with only storyboard art."""

from __future__ import annotations

from datetime import UTC, datetime

from domain.enums import CreatorCommandType
from services.media_files.local_execution import _timeline_execution
from services.project_files.models import (
    ArtifactSlot,
    ArtifactVersion,
    ElementLocation,
    ElementOutput,
    IndexedFile,
    Project,
    R2VCreation,
    TimelineElement,
    TimelineSpan,
)


def test_compose_uses_selected_storyboard_when_generated_video_is_missing() -> (
    None
):
    """A provider failure should not make a storyboarded Element unrenderable."""

    now = datetime(2026, 1, 1, tzinfo=UTC)
    file_id = "file-storyboard"
    version_id = "artifact-version-storyboard"
    slot_id = "element:elem:storyboard-only:storyboard"
    checksum = "a" * 64
    project = Project.new(
        project_id="project-storyboard-fallback",
        name="Storyboard fallback",
    )
    project.assets.files_by_id[file_id] = IndexedFile(
        file_id=file_id,
        kind="artifact_payload",
        relative_uri=f"assets/artifacts/{file_id}.png",
        sha256=checksum,
        size_bytes=12,
        media_type="image/png",
        created_at=now,
    )
    project.assets.artifact_slots_by_id[slot_id] = ArtifactSlot(
        slot_id=slot_id,
        kind="r2v_storyboard_image",
        owner_ref="element:elem:storyboard-only",
        version_ids=[version_id],
        selected_version_id=version_id,
    )
    project.assets.artifact_versions_by_id[version_id] = ArtifactVersion(
        version_id=version_id,
        slot_id=slot_id,
        kind="r2v_storyboard_image",
        owner_ref="element:elem:storyboard-only",
        name="Storyboard still",
        file_id=file_id,
        checksum=checksum,
        based_on_generation=0,
        created_at=now,
    )
    element = TimelineElement(
        element_id="elem:storyboard-only",
        label="storyboard only",
        span=TimelineSpan(start_tick=0, duration_tick=4_800),
        location=ElementLocation(),
        creation=R2VCreation(
            storyboard_prompt="one still",
            video_prompt="turn the still into a video",
        ),
        outputs={"storyboard": ElementOutput(slot_id=slot_id)},
        render_source=None,
    )
    timeline = project.timelines.items["timeline:main"]
    timeline.elements_by_id[element.element_id] = element
    project = Project.model_validate(project.model_dump(mode="json"))

    resolved = _timeline_execution(
        project=project,
        timeline=project.timelines.items["timeline:main"],
        target_ref="timeline:main",
        command=CreatorCommandType.COMPOSE_FINAL_VIDEO,
    )

    assert len(resolved.inputs) == 1
    assert resolved.inputs[0].version_id == version_id
    assert resolved.inputs[0].media_type == "image/png"
    assert resolved.inputs[0].end_seconds == 4.8
