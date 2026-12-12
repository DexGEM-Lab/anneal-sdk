"""AR label overlay input for time-synced offline rendering.

Two documents live here. The frozen render sidecar (what the renderer
consumes; web freezes the field set)::

    {"schema": "ego-anno-ar-labels/v1",
     "content_sha256": "<sha256 of the canonical segments list>",
     "canonical_input_id": "<canonical job/clip id>",
     "input_sha256": "<sha256 of the rendered video file bytes>",
     "timebase": {"clock": "uploaded_video_seconds", "origin": "first_frame_pts",
                  "half_open": true, "fps": 15.0},
     "target_identity_sha256": "<pinned AR runtime identity>" | null,
     "segments": [{"start_sec": 1.2, "end_sec": 3.4, "subtask": "..."}, ...]}

and the minimal binding artifact ``{"schema", "clock", "labels"}`` whose
whole-document :func:`identity` the AR binding layer records. Segment seconds
are 0-based on the timeline of the video actually being rendered (the
uploaded clip for both pipelines: the processed 15 fps upload for e2e, the
original upload for DAG), intervals are half-open [start_sec, end_sec), gaps
are legal, and overlapping intervals render as parallel lines. The renderer
never invents labels: absent input produces an explicit notice, never text
derived from other fields or models, and ``target_identity_sha256`` is null
when the AR runtime identity is not verified.
"""
import hashlib
import json
import math
from pathlib import Path
import re

SCHEMA = "ego-anno-ar-labels/v1"
ACTIVITIES_SCHEMA = "anneal.ar.activities.v1"
SEMANTICS_V2_SCHEMA = "anneal.semantics.v2"
CLOCK = "clip_local_seconds"
SEGMENT_KEYS = ("start_sec", "end_sec", "subtask")
TIMEBASE = {"clock": "uploaded_video_seconds", "origin": "first_frame_pts", "half_open": True}
RENDER_IDENTITY_SCHEMA = "anneal-labeled-render/v1"
RENDER_RECIPE_VERSION = 3
# Frozen with the backend: the integer recipe version is part of render_identity.
# Changing pixels requires a new integer, not just a human-readable recipe ID.
RENDERER_RECIPE_ID = "egodex-render/0.6.3-measured-only/v1"
RENDERER_VERSION = "0.6.3"


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256(payload):
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _segments(raw, field):
    """Normalize a raw segment list to sorted [(start, end, subtask)]."""
    if not isinstance(raw, list):
        raise ValueError("{} must be a list of segments".format(field))
    segments = []
    for index, segment in enumerate(raw):
        if not isinstance(segment, dict) or set(segment) != set(SEGMENT_KEYS):
            raise ValueError("{}[{}] must contain exactly start_sec, end_sec and subtask".format(field, index))
        start, end, text = segment["start_sec"], segment["end_sec"], segment["subtask"]
        for name, value in (("start_sec", start), ("end_sec", end)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("{}[{}].{} must be a finite number".format(field, index, name))
        if not 0 <= start < end:
            raise ValueError("{}[{}] must satisfy 0 <= start_sec < end_sec".format(field, index))
        if not isinstance(text, str) or not text.strip() or "\x00" in text:
            raise ValueError("{}[{}].subtask must be non-blank text".format(field, index))
        segments.append((float(start), float(end), " ".join(text.split())))
    segments.sort(key=lambda item: (item[0], item[1], item[2]))
    return segments


def _sha256_field(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("{} must be 64 lowercase hex characters".format(name))
    return value


def validate(document):
    """Validate the minimal binding document; return sorted segment triples."""
    if not isinstance(document, dict):
        raise ValueError("labels document must be a JSON object")
    if document.get("schema") != SCHEMA:
        raise ValueError("labels schema must be {}".format(SCHEMA))
    if document.get("clock") != CLOCK:
        raise ValueError("labels clock must be {} (0-based seconds of the rendered video)".format(CLOCK))
    return _segments(document.get("labels"), "labels")


def identity(document):
    """sha256 of the canonical minimal document, as the AR bindings record it."""
    segments = validate(document)
    canonical = {"schema": SCHEMA, "clock": CLOCK,
                 "labels": [dict(zip(SEGMENT_KEYS, segment)) for segment in segments]}
    return _sha256(canonical)


def content_sha256(segments):
    """sha256 of the canonical segments list (float start/end, stable order).

    This exact formula is frozen with the web store: normalize start/end to
    float, sort by (start_sec, end_sec, subtask), then hash the compact JSON
    of the segment objects. Nothing else may be hashed.
    """
    return _sha256([dict(zip(SEGMENT_KEYS, segment)) for segment in segments])


def validate_timebase(timebase):
    """Validate the frozen timebase object; return it normalized.

    The object carries exactly six fields: the three clock constants plus
    ``fps``, ``duration_sec`` and ``record_offset_sec`` (the label clock's
    rate, extent and offset on the uploaded video). Both sides of the
    render identity hash exactly this object.
    """
    if not isinstance(timebase, dict):
        raise ValueError("timebase must be an object")
    if set(timebase) != set(TIMEBASE) | {"fps", "duration_sec", "record_offset_sec"}:
        raise ValueError("timebase must contain exactly clock, origin, half_open, "
                         "fps, duration_sec and record_offset_sec")
    for key, value in TIMEBASE.items():
        if timebase.get(key) != value:
            raise ValueError("timebase.{} must be {!r}".format(key, value))
    normalized = {"clock": timebase["clock"], "origin": timebase["origin"], "half_open": True}
    for key in ("fps", "duration_sec", "record_offset_sec"):
        value = timebase.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("timebase.{} must be a finite number".format(key))
        if key == "record_offset_sec":
            if value < 0:
                raise ValueError("timebase.record_offset_sec must be >= 0")
        elif value <= 0:
            raise ValueError("timebase.{} must be positive".format(key))
        normalized[key] = float(value)
    return normalized


def validate_sidecar(document):
    """Validate the frozen label sidecar; return a dict of its checked fields.

    The declared content_sha256 must match the canonical segments payload: a
    misassembled or tampered sidecar is a hard render error, never a render
    with approximate labels.
    """
    if not isinstance(document, dict):
        raise ValueError("labels sidecar must be a JSON object")
    if document.get("schema") != SCHEMA:
        raise ValueError("labels sidecar schema must be {}".format(SCHEMA))
    segments = _segments(document.get("segments"), "segments")
    declared = _sha256_field(document.get("content_sha256"), "content_sha256")
    if content_sha256(segments) != declared:
        raise ValueError("labels sidecar content_sha256 does not match its segments")
    canonical_input_id = document.get("canonical_input_id")
    if not isinstance(canonical_input_id, str) or not canonical_input_id.strip():
        raise ValueError("canonical_input_id must be non-blank text")
    input_sha256 = _sha256_field(document.get("input_sha256"), "input_sha256")
    timebase = validate_timebase(document.get("timebase"))
    target = document.get("target_identity_sha256")
    if target is not None:
        target = _sha256_field(target, "target_identity_sha256")
    # The served envelope may carry additive metadata (job_id,
    # labeling_sha256, quality_state, quality_reason); only the required
    # subset is validated, additive fields are tolerated.
    if "labeling_sha256" in document and document["labeling_sha256"] != declared:
        raise ValueError("envelope labeling_sha256 does not match its segments")
    return {"segments": segments, "content_sha256": declared,
            "canonical_input_id": canonical_input_id.strip(), "input_sha256": input_sha256,
            "timebase": timebase, "target_identity_sha256": target}


def validate_raw_wgo(document):
    """Validate a raw ``ar-wgo.json`` segment list into the sidecar shape.

    Accepts ``[{"start_sec": ..., "end_sec": ..., "subtask": "..."}, ...]``
    as produced directly by the E2E AR stage without an outer sidecar envelope.
    """
    if not isinstance(document, list):
        raise ValueError("raw ar-wgo labels must be a JSON list of segments")
    segments = _segments(document, "wgo")
    return {"segments": segments, "content_sha256": content_sha256(segments),
            "canonical_input_id": None, "input_sha256": None,
            "timebase": None, "target_identity_sha256": None}


def validate_semantics_v2(document):
    """Validate an ``anneal.semantics.v2`` document into the sidecar shape."""
    if not isinstance(document, dict) or document.get("schema") != SEMANTICS_V2_SCHEMA:
        raise ValueError("semantics v2 document must declare schema '{}'".format(SEMANTICS_V2_SCHEMA))
    raw_actions = document.get("atomic_actions")
    if not isinstance(raw_actions, list):
        raise ValueError("semantics v2 atomic_actions must be a JSON list")
    converted = []
    for item in raw_actions:
        if not isinstance(item, dict):
            raise ValueError("semantics v2 atomic_actions entries must be JSON objects")
        left = item.get("left_hand")
        right = item.get("right_hand")
        bimanual = item.get("bimanual")
        summary = item.get("summary") or ""
        if left and right:
            subtask = "L: {}, R: {}".format(left, right)
        elif left:
            subtask = "L: {}".format(left)
        elif right:
            subtask = "R: {}".format(right)
        elif bimanual:
            subtask = str(bimanual)
        else:
            subtask = str(summary)
        converted.append(
            {
                "start_sec": item.get("start_sec"),
                "end_sec": item.get("end_sec"),
                "subtask": subtask,
            }
        )
    segments = _segments(converted, "atomic_actions")
    return {
        "segments": segments,
        "content_sha256": content_sha256(segments),
        "canonical_input_id": None,
        "input_sha256": None,
        "timebase": None,
        "target_identity_sha256": None,
    }


def render_identity(job_id, dm_result_sha256, labeling_sha256, sidecar):
    """sha256 of the canonical render-identity object (the frozen formula).

    ``labeling_sha256`` is the sidecar's content_sha256, or None for an
    explicitly unlabeled render; ``sidecar`` is the validated sidecar dict
    (or None). No fields beyond the frozen set are ever added.
    """
    if sidecar is None:
        if labeling_sha256 is not None:
            raise ValueError("an unlabeled render has no labeling_sha256")
        canonical_input_id = input_sha256 = timebase = target = None
    else:
        if labeling_sha256 != sidecar["content_sha256"]:
            raise ValueError("labeling_sha256 must be the sidecar content_sha256")
        canonical_input_id = sidecar["canonical_input_id"]
        input_sha256 = sidecar["input_sha256"]
        timebase = sidecar["timebase"]
        target = sidecar["target_identity_sha256"]
    payload = {"schema": RENDER_IDENTITY_SCHEMA, "job_id": job_id,
               "dm_result_sha256": _sha256_field(dm_result_sha256, "dm_result_sha256"),
               "labeling_sha256": labeling_sha256, "canonical_input_id": canonical_input_id,
               "input_sha256": input_sha256, "timebase": timebase,
               "target_identity_sha256": target, "render_recipe_version": RENDER_RECIPE_VERSION}
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("job_id must be non-blank text")
    return _sha256(payload)


def active(segments, time_seconds):
    """Subtask texts whose half-open interval contains the presentation time."""
    return [text for start, end, text in segments if start <= time_seconds < end]


_LR_SEGMENT_RE = re.compile(r"^L:\s*(.+?)(?:,\s*|\s+\|\s+|\s*;\s*)R:\s*(.+)$")
_L_ONLY_SEGMENT_RE = re.compile(r"^L:\s*(.+)$")
_R_ONLY_SEGMENT_RE = re.compile(r"^R:\s*(.+)$")


def _parse_lr_text(text):
    """Split ``L: ..., R: ...`` notation into ``(left_text, right_text)``, or ``(None, None)``."""
    stripped = str(text or "").strip()
    match = _LR_SEGMENT_RE.match(stripped)
    if match:
        return match.group(1).strip(), match.group(2).strip()
    match = _L_ONLY_SEGMENT_RE.match(stripped)
    if match:
        return match.group(1).strip(), None
    match = _R_ONLY_SEGMENT_RE.match(stripped)
    if match:
        return None, match.group(1).strip()
    return None, None


def _append_merged_segment(track, start, end, text, gap_tol=1e-3):
    """Append ``(start, end, text)`` to ``track``, merging adjacent identical segments."""
    start_f, end_f = float(start), float(end)
    if track and track[-1][2] == text and abs(track[-1][1] - start_f) <= gap_tol:
        prev_start, prev_end, prev_text = track[-1]
        track[-1] = (prev_start, max(prev_end, end_f), prev_text)
    else:
        track.append((start_f, end_f, text))


def parse_bilateral_tracks(segments):
    """Split bilateral ``L:`` / ``R:`` segments into tracks with ``=`` carry-over resolved.

    Resolves ``L: =`` and ``R: =`` to the most recent non-``=`` action seen on
    that hand and merges adjacent identical intervals on each hand track.
    Legacy free-form segments without ``L:`` / ``R:`` prefixes fall back to the
    single ``subtask`` track unchanged.
    """
    if not segments:
        return {
            "is_bilateral": False,
            "left": [],
            "right": [],
            "subtask": [],
            "resolved": [],
        }

    left_track = []
    right_track = []
    subtask_track = []
    resolved = []
    last_left = None
    last_right = None
    has_bilateral = False

    for start, end, text in segments:
        left_raw, right_raw = _parse_lr_text(text)
        if left_raw is None and right_raw is None:
            _append_merged_segment(subtask_track, start, end, text)
            resolved.append((float(start), float(end), text))
            continue

        has_bilateral = True
        left_val = None
        if left_raw is not None:
            if left_raw == "=" and last_left is not None:
                left_val = last_left
            else:
                left_val = left_raw
                if left_raw != "=":
                    last_left = left_raw
            _append_merged_segment(left_track, start, end, left_val)

        right_val = None
        if right_raw is not None:
            if right_raw == "=" and last_right is not None:
                right_val = last_right
            else:
                right_val = right_raw
                if right_raw != "=":
                    last_right = right_raw
            _append_merged_segment(right_track, start, end, right_val)

        if left_val is not None and right_val is not None:
            resolved_text = "L: {}, R: {}".format(left_val, right_val)
        elif left_val is not None:
            resolved_text = "L: {}".format(left_val)
        else:
            resolved_text = "R: {}".format(right_val)
        resolved.append((float(start), float(end), resolved_text))

    return {
        "is_bilateral": has_bilateral,
        "left": left_track,
        "right": right_track,
        "subtask": subtask_track,
        "resolved": resolved,
    }


def validate_activities(document):
    """Validate an ``anneal.ar.activities.v1`` document.

    Returns a normalized sorted list of
    ``(start_sec, end_sec, label, segment_start, segment_end)`` tuples.
    An empty ``activities`` list is valid.
    """
    if not isinstance(document, dict):
        raise ValueError("activities document must be a JSON object")
    if document.get("schema") != ACTIVITIES_SCHEMA:
        raise ValueError("activities schema must be {}".format(ACTIVITIES_SCHEMA))
    raw_items = document.get("activities")
    if not isinstance(raw_items, list):
        raise ValueError("activities must be a list")
    normalized = []
    for index, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError("activities[{}] must be an object".format(index))
        label = item.get("label")
        if not isinstance(label, str) or not label.strip() or "\x00" in label:
            raise ValueError("activities[{}].label must be non-blank text".format(index))
        start = item.get("start_sec")
        end = item.get("end_sec")
        for field_name, value in (("start_sec", start), ("end_sec", end)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("activities[{}].{} must be a finite number".format(index, field_name))
        if not 0 <= start < end:
            raise ValueError("activities[{}] must satisfy 0 <= start_sec < end_sec".format(index))
        seg_start = item.get("segment_start")
        seg_end = item.get("segment_end")
        for field_name, value in (("segment_start", seg_start), ("segment_end", seg_end)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError("activities[{}].{} must be a non-negative integer or null".format(index, field_name))
        if seg_start is not None and seg_end is not None and seg_start > seg_end:
            raise ValueError("activities[{}] must satisfy segment_start <= segment_end".format(index))
        normalized.append((float(start), float(end), " ".join(label.split()), seg_start, seg_end))
    normalized.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    return normalized


def load_activities(path):
    """Read and validate an ``anneal.ar.activities.v1`` or ``anneal.semantics.v2`` JSON file."""
    activities_path = Path(path)
    try:
        raw_text = activities_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("cannot read activities file {}: {}".format(activities_path, exc)) from exc
    try:
        document = json.loads(raw_text)
    except ValueError as exc:
        raise ValueError("malformed activities JSON {}: {}".format(activities_path, exc)) from exc
    if isinstance(document, dict) and document.get("schema") == SEMANTICS_V2_SCHEMA:
        v1_like = {
            "schema": ACTIVITIES_SCHEMA,
            "activities": [
                {
                    "label": act.get("label"),
                    "start_sec": act.get("start_sec"),
                    "end_sec": act.get("end_sec"),
                    "segment_start": None,
                    "segment_end": None,
                }
                for act in (document.get("activities") or [])
                if isinstance(act, dict)
            ],
        }
        return validate_activities(v1_like)
    return validate_activities(document)


def discover_sibling_activities(labels_path):
    """Return a valid sibling ``ar-activities.json`` or ``activities.json`` next to ``labels_path``."""
    parent = Path(labels_path).parent
    for filename in ("ar-activities.json", "activities.json"):
        candidate = parent / filename
        if not candidate.is_file():
            continue
        try:
            load_activities(candidate)
        except ValueError:
            continue
        return candidate
    return None


def active_activity(activities, time_seconds, active_segment_indices=None):
    """Return the active activity label at ``time_seconds``, or ``None``.

    Matches ``start_sec <= time_seconds < end_sec``. When multiple activities
    overlap at a timestamp tie, disambiguates via ``active_segment_indices``
    against ``[segment_start, segment_end]``. Also handles sub-millisecond
    boundary ties when an active segment belongs to an activity.
    """
    if not activities:
        return None
    time_matches = [entry for entry in activities if entry[0] <= time_seconds < entry[1]]
    if len(time_matches) == 1:
        return time_matches[0][2]
    if len(time_matches) > 1:
        if active_segment_indices:
            for entry in time_matches:
                seg_start, seg_end = entry[3], entry[4]
                if seg_start is not None and seg_end is not None:
                    if any(seg_start <= idx <= seg_end for idx in active_segment_indices):
                        return entry[2]
        return time_matches[0][2]
    if active_segment_indices:
        for entry in activities:
            seg_start, seg_end = entry[3], entry[4]
            if seg_start is not None and seg_end is not None:
                if (
                    entry[0] - 1e-3 <= time_seconds <= entry[1] + 1e-3
                    and any(seg_start <= idx <= seg_end for idx in active_segment_indices)
                ):
                    return entry[2]
    return None
