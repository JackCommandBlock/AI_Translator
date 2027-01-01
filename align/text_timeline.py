"""Global assignment with constraints on both events and constituent observations."""
from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from color.multiframe import delta
from color.outline import fuse_colors
from .postprocess import combinations_for, consolidate, hint, similarity


@dataclass
class EventMatch:
    event_id: int
    track_ids: list
    observation_ids: list
    scores: dict
    ambiguity: str
    text: str
    confidence: float | None
    content_type: str
    color: dict


def _candidate(e, t, obs, speech, style):
    ids = [i for i in t["observation_ids"] if e.start_ms <= obs[i]["time_ms"] < e.end_ms]
    if not ids:
        return None
    times = [obs[i]["time_ms"] for i in ids]
    duration = max(1, e.duration_ms)
    coverage = (max(times)-min(times))/duration
    center = abs((min(times)+max(times))-(e.start_ms+e.end_ms))/duration
    visual = t["visual_type"]
    kind, expected = t["content_type"], hint(e)
    verbal = expected in ("dialogue", "narration")
    spoken = similarity(speech, t["text"].replace(r"\N", ""))
    x, y, r, b = t["bbox"]
    if verbal and spoken < .35 and not t.get("punctuation"):
        if b < .68 and len(t["text"]) == 1 and r-x < .15:
            return None
        if t["text"].strip("0〇○∞") == "" and (r-x) < 1.15*(b-y):
            return None
    if verbal and b < .65 and duration > 900 and coverage < .15 and center > .72 and spoken < .3:
        return None
    if verbal and b < .60 and b-y < .065 and r-x < .2 and spoken < .4:
        return None
    if verbal and visual in ("label", "scene", "vertical", "effect") and spoken < .45:
        return None
    weak_single = len(t["text"]) == 1 and (t["confidence"] or 0) < .55
    if verbal and not t.get("punctuation") and (b-y < .036 or weak_single) and spoken < .4:
        return None
    if verbal and speech and spoken < .15 and visual != "subtitle" and b < .65:
        return None
    # Restrict even color evidence to the event, including both lines of a group.
    eligible = [i for i in t["representatives"] if i in ids]
    best = sorted(eligible or ids, key=lambda i: -obs[i]["sharpness"])[:5]
    color = fuse_colors([obs[i] for i in best])
    affinity = 0
    if style and color["rgb"] and color["confidence"] >= .6:
        affinity = max(0, 1-delta(style.primary, color["rgb"])/25)
        if (color["outline"] and (color["outline_confidence"] or 0) >= .65
                and not color["outline_dynamic"] and style.outline_w > 0):
            stroke = max(0, 1-delta(style.outline, color["outline"])/25)
            affinity = .65*affinity + .35*stroke
    target_y = (1-(style.alignment-1)//3*.5) if style else .9
    scores = dict(time=.32*coverage+.15*(1-center), speech=.34*spoken,
                  position=.13*(1-abs((y+b)/2-target_y)), style=.08*affinity,
                  category=.22*int(expected == kind), recognition=.12*(t["confidence"] or 0),
                  multiline=t.get("multiline", 0))
    if verbal and visual == "subtitle":
        scores["position"] += .10
    if expected not in ("unknown", "dialogue"):
        kind = expected
    if sum(scores.values()) < (.42 if verbal else .23):
        return None
    return EventMatch(e.id, t["members"], ids, scores, "", t["text"], t["confidence"], kind, color)


def match_events_to_tracks(events, tracks, obs, asr, cfg, styles):
    lines = consolidate(tracks, events, obs)
    owner = {i: t["track_id"] for t in tracks for i in t["observation_ids"]}
    options, resources = [], defaultdict(list)
    for e in events:
        speech = asr.get(e.id, {}).get("text", "")
        active = []
        for t in lines:
            if e.start_ms > t["end_ms"] or t["start_ms"] >= e.end_ms:
                continue
            ids = [i for i in t["observation_ids"] if e.start_ms <= obs[i]["time_ms"] < e.end_ms]
            if ids:
                members = sorted({owner[i] for i in ids})
                active.append(dict(t, observation_ids=ids, members=members))
        if cfg.enable_multiline:
            active += list(combinations_for(active, obs, speech))
        for line in active:
            match = _candidate(e, line, obs, speech, styles.get(e.style))
            if match is None:
                continue
            resources["event", e.id].append(len(options))
            for i in line["observation_ids"]:
                resources["obs", i].append(len(options))
            options.append(match)
    if not options:
        return {}
    # An event chooses at most one candidate. Groups consume every member's observations.
    rows, cols = zip(*((r, c) for r, indices in enumerate(resources.values()) for c in indices))
    matrix = csc_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(resources), len(options)))
    scores = np.array([sum(m.scores.values()) for m in options])
    result = milp(-scores, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, 0, 1))
    if not result.success:
        raise RuntimeError(result.message)
    matches = {}
    for j in np.flatnonzero(result.x > .5):
        m = options[j]
        if any(k != j and scores[k] >= scores[j]-.035 for k in resources["event", m.event_id]):
            m.ambiguity = "候选得分接近或轨道冲突"
        matches[m.event_id] = asdict(m)
    return matches
