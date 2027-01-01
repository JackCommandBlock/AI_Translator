import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from align.postprocess import classify
from align.text_timeline import match_events_to_tracks
from align.visual_tracker import Tracker, VisualObservation
from ass import parse_ass, parse_styles, write_ass
from color.decisions import decide
from color.extractor import extract
from color.multiframe import delta, fuse
from color.outline import fuse_colors, measure_outline
from main import Config, build_pipeline, main
from ocr.pipeline import sampling
from ocr.recognizer import Recognizer, vote
from positioning import position_subtitles
from positioning.geometry import event_box
from settings import VisualConfig


TEMPLATE = "未定义#正文#1"
HEADER = """[Script Info]
PlayResX: 1920
PlayResY: 1080
[V4+ Styles]
Format: Extra, PrimaryColour, Name, Fontsize, Fontname, OutlineColour, MarginV
Style: abc,&H71C7C805,未定义#正文#1,090,Resource Han Rounded CN,&H00202A34,140
"""
EVENTS = """[Events]
Format: Start, Style, End, Layer, Text, Extra
Dialogue: 0:00:00.00,未定义#正文#1,0:00:01.00,2,,foo
Comment: untouched
; keep
Dialogue: 0:00:01.00,未定义#正文#1,0:00:02.00,2,,bar
[Other]
arbitrary"""
PINK = [249, 154, 179]


def match(rgb, ids=(0,)):
    return dict(observation_ids=list(ids), content_type="dialogue", track_ids=[0], ambiguity="",
                color=dict(rgb=rgb, confidence=.95, frames=3, mode="fill", dynamic=False))


def observation(index, time, box, rgb=PINK):
    return dict(observation_id=index, frame_index=time, time_ms=time, bbox=box, sharpness=5,
                content_type="unknown", detection_confidence=.91,
                color=dict(rgb=rgb, confidence=.95, mode="fill"))


def track(i, obs, text="日本語"):
    return dict(track_id=i, observation_ids=[o["observation_id"] for o in obs],
                representatives=[o["observation_id"] for o in obs], bbox=obs[0]["bbox"],
                start_ms=obs[0]["time_ms"], end_ms=obs[-1]["time_ms"], text=text,
                confidence=.95, visual_type="subtitle")


class ProjectTest(TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.root = Path(self.temp)
        self.source = self.root/"in.ass"
        self.output = self.root/"out.ass"
        self.cfg = VisualConfig()
        self.load()

    def load(self, extra="", events=EVENTS):
        self.source.write_bytes((HEADER+extra+events).replace("\n", "\r\n").encode("utf-8-sig"))
        self.ass = parse_ass(self.source)
        self.styles = parse_styles(self.ass)
        self.events = self.ass.events

    def test_roundtrip_and_clone(self):
        write_ass(self.ass, self.output)
        self.assertEqual(self.output.read_bytes(), self.source.read_bytes())
        decisions, generated, _ = decide(self.events, {0: match(PINK), 1: match(PINK)}, self.styles, self.cfg)
        self.assertEqual(len(generated), 1)
        self.assertEqual(generated[0]["line"],
                         "Style: abc,&H71B39AF9,自动_F99AB3#正文#1,090,Resource Han Rounded CN,&H00202A34,140")
        write_ass(self.ass, self.output, {0: "a,b,c"}, {0: decisions[0]["target"]}, generated)
        result = parse_ass(self.output)
        self.assertEqual(result.events[0].text, "a,b,c")
        self.assertEqual(result.events[0].style, generated[0]["name"])
        self.assertEqual(result.events[1].values, self.events[1].values)
        self.assertEqual(result.events[1].line_index, result.events[0].line_index+3)
        self.assertEqual(parse_styles(result)[TEMPLATE].values, self.styles[TEMPLATE].values)
        self.assertFalse(decide(result.events, {0: match(PINK)}, parse_styles(result), self.cfg)[1])
        with self.assertRaises(ValueError):
            write_ass(self.ass, self.source)

    def test_exact_example(self):
        self.source.write_text("[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, X\n"
                               "Style: 未定义#正文#1,Resource Han Rounded CN,90,&H00C7C805,unchanged", encoding="utf8")
        style = parse_styles(parse_ass(self.source))[TEMPLATE]
        self.assertEqual(style.clone("自动_F99AB3#正文#1", PINK),
                         "Style: 自动_F99AB3#正文#1,Resource Han Rounded CN,90,&H00B39AF9,unchanged")

    def test_palette_ambiguity_and_protection(self):
        line = "Style: abc,&H00B39AF9,A#正文#1,090,Resource Han Rounded CN,&H00202A34,140\n"
        self.load(line)
        self.assertEqual(decide(self.events, {0: match(PINK)}, self.styles, self.cfg)[0][0]["target"], "A#正文#1")
        self.load(line+line.replace("A#", "B#"))
        d, g, _ = decide(self.events, {0: match(PINK)}, self.styles, self.cfg)
        self.assertTrue(d[0]["review"])
        self.assertEqual(d[0]["target"], TEMPLATE)
        self.assertFalse(g)
        for tag in (r"{\1c&H0000FF&}", r"{\t(\c&HFFFF00&)}", r"{\k12}"):
            self.events[0].text = tag
            self.assertFalse(decide(self.events, {0: match([50, 70, 255])}, self.styles, self.cfg)[1])
        self.events[0].text = ""
        self.assertFalse(decide(self.events, {0: match(PINK)}, {}, self.cfg)[1])

    def test_color_modes_and_low_confidence(self):
        for fill, stroke in [(PINK, [0]*3), ([15]*3, [255]*3), ([240]*3, [0]*3),
                             ([140]*3, [0]*3), ([255]*3, [255, 0, 0])]:
            crop = np.full((90, 280, 3), 128, np.uint8)
            for i in range(15, 255, 30):
                crop[15:65, i:i+23] = stroke[::-1]
                crop[20:60, i+5:i+18] = fill[::-1]
            c = extract(crop)
            self.assertEqual(c["fill"], fill)
            self.assertEqual(c["rgb"], stroke if fill == [255]*3 else fill)
        self.assertFalse(extract(np.zeros_like(crop)))
        self.assertAlmostEqual(delta([255]*3, [0]*3), 100, places=1)
        self.assertTrue(fuse([dict(rgb=x, confidence=.95) for x in (PINK, [0]*3)])["dynamic"])
        m = match(PINK)
        m["color"]["confidence"] = .3
        self.assertFalse(decide(self.events, {0: m}, self.styles, self.cfg)[1])

    def test_inner_stroke_and_white_core(self):
        for fill, stroke in [(PINK, [0]*3), ([255]*3, [193, 28, 34])]:
            crop = np.full((90, 280, 3), 128, np.uint8)
            for i in range(15, 255, 30):
                crop[10:70, i-4:i+27] = 255
                crop[15:65, i:i+23] = stroke[::-1]
                crop[20:60, i+5:i+18] = fill[::-1]
            # A thick red outline can dominate the initial color estimate.
            initial = stroke if fill == [255]*3 else fill
            measured = measure_outline(crop, initial)
            self.assertEqual(measured["outline"], stroke)
            self.assertGreater(measured["outline_confidence"], .75)
            c = dict(rgb=initial, fill=initial, confidence=.95)
            c.update(measured)
            result = fuse_colors([dict(color=c, frame_index=i) for i in (1, 1, 2)])
            self.assertEqual(result["rgb"], fill)
            self.assertEqual(result["outline"], stroke)
            self.assertEqual(result["outline_frames"], 2)

    def test_thin_stroke_and_unreliable_frames(self):
        crop = np.full((50, 90, 3), 255, np.uint8)
        crop[7:43, 31:59] = [4, 0, 0]
        crop[8:42, 32:58] = PINK[::-1]
        measured = measure_outline(crop, PINK)
        self.assertEqual(measured["outline"], [0, 0, 0])
        c = dict(rgb=PINK, confidence=.96, **measured)
        colors = [c, c] + [dict(c, outline_confidence=.1)]*3
        result = fuse_colors([dict(color=color, frame_index=i) for i, color in enumerate(colors)])
        self.assertLessEqual(result["outline_confidence"], .4)
        self.assertEqual(result["outline_frames"], 2)

    def test_same_fill_reuse_matching_outline(self):
        line = "Style: abc,&H00B39AF9,A#正文#1,090,Resource Han Rounded CN,&H00000000,140\n"
        self.load(line + line.replace("A#", "B#").replace("00000000", "00FFFFFF"))
        self.events[0].style = "A#正文#1"
        m = match(PINK)
        m["color"].update(outline=[255]*3, outline_confidence=.94, outline_frames=3)
        decisions, generated, _ = decide(self.events, {0: m, 1: m}, self.styles, self.cfg)
        self.assertFalse(generated)
        for d in decisions.values():
            self.assertEqual(d["target"], "B#正文#1")
            self.assertEqual(d["outline_action"], "reuse")
        self.events[0].style = "B#正文#1"
        d = decide(self.events, {0: m}, self.styles, self.cfg)[0][0]
        self.assertEqual((d["action"], d["outline_action"]), ("keep", "keep"))

    def test_recheck_color_pair_after_style_creation(self):
        self.load("Style: abc,&H009196F8,A#正文#1,090,Resource Han Rounded CN,&H00FFFFFF,140\n")
        matches = {0: match([214, 144, 131]), 1: match([229, 167, 156])}
        for m in matches.values():
            m["color"].update(outline=[52, 42, 32], outline_confidence=.95, outline_frames=3)
        for events in (self.events, self.events[::-1]):
            d, generated, _ = decide(events, matches, self.styles, self.cfg)
            self.assertEqual(len(generated), 1)
            self.assertEqual(d[0]["target"], generated[0]["name"])
            self.assertEqual(d[0]["action"], "reuse")
            self.assertEqual(d[0]["outline_action"], "keep")
        matches[0]["color"]["outline"] = [0, 255, 0]
        d, _, _ = decide(self.events, matches, self.styles, self.cfg)
        self.assertEqual(d[0]["target"], TEMPLATE)
        self.assertTrue(d[0]["review"])

    def test_outline_only_and_protected_events(self):
        self.load("Style: abc,&H00B39AF9,A#正文#1,090,Resource Han Rounded CN,&H80000000,140\n")
        self.events[0].style = "A#正文#1"
        m = match(PINK)
        m["color"].update(outline=[12, 120, 240], outline_confidence=.94, outline_frames=3)

        def decision(**changes):
            row = dict(m, color=dict(m["color"], **changes))
            return decide(self.events, {0: row}, self.styles, self.cfg)[0][0]

        self.assertEqual(decision()["outline_action"], "create")
        self.assertEqual(decision()["action"], "create")
        self.assertEqual(decision(outline_confidence=.3)["target"], "A#正文#1")
        self.assertEqual(decision(outline_frames=1)["target"], "A#正文#1")
        self.assertEqual(decision(outline_dynamic=True)["target"], "A#正文#1")
        for tag in (r"{\3c&HFFFFFF&}", r"{\3a&H80&}", r"{\bord0}", r"{\xbord3}"):
            self.events[0].text = tag + "字幕"
            self.assertEqual(decision()["target"], "A#正文#1")
        self.events[0].text = ""
        self.styles[self.events[0].style].outline_w = 0
        self.assertEqual(decision()["target"], "A#正文#1")

    def test_outline_variant_roundtrip_and_reuse(self):
        source = "A#正文#1"
        self.load("Style: xyz,&H71b39af9,A#正文#1,083,Other Font,&H80000000,120\n",
                  EVENTS.replace(TEMPLATE, source))
        matches = {i: match([248, 154, 179]) for i in (0, 1)}
        for i, row in matches.items():
            row["color"].update(outline=[12+i, 120, 240], outline_confidence=.94, outline_frames=3)
        d, generated, palette = decide(self.events, matches, self.styles, self.cfg)
        self.assertEqual(len(generated), 1)
        name = d[0]["target"]
        self.assertEqual(d[1]["target"], name)
        self.assertEqual(generated[0]["template"], source)
        self.assertEqual(generated[0]["line"],
                         f"Style: xyz,&H71b39af9,{name},083,Other Font,&H80F0780C,120")
        self.assertEqual(palette[name].primary, tuple(PINK))
        self.assertEqual(palette[name].outline, (12, 120, 240))
        write_ass(self.ass, self.output, styles={i: x["target"] for i, x in d.items()}, generated=generated)
        result = parse_ass(self.output)
        styles = parse_styles(result)
        self.assertEqual(styles[source].values, self.styles[source].values)
        self.assertEqual(styles[name].values, palette[name].values)
        self.assertEqual([e.text for e in result.events], [e.text for e in self.events])
        self.assertFalse(decide(result.events, matches, styles, self.cfg)[1])

    def test_new_fill_multiple_outlines_without_unused_style(self):
        matches = {i: match(PINK) for i in (0, 1)}
        for i, row in matches.items():
            row["color"].update(outline=[[12, 120, 240], [255]*3][i], outline_confidence=.94,
                                outline_frames=3)
        d, generated, palette = decide(self.events, matches, self.styles, self.cfg)
        self.assertEqual(len(generated), 2)
        self.assertEqual(set(palette), {TEMPLATE, d[0]["target"], d[1]["target"]})
        self.assertTrue(all(row["template"] == TEMPLATE for row in generated))
        for i, row in matches.items():
            variant = palette[d[i]["target"]]
            self.assertEqual(variant.primary, tuple(PINK))
            self.assertEqual(variant.outline, tuple(row["color"]["outline"]))
        write_ass(self.ass, self.output, styles={i: x["target"] for i, x in d.items()}, generated=generated)

    def test_short_sampling_and_ctc(self):
        self.events[0].end_ms = 10
        plan, _ = sampling(self.events, 24, 48)
        self.assertIn(0, plan)
        self.assertEqual(len(plan), 6)
        decoder = Recognizer.__new__(Recognizer)
        decoder.chars = ["", "に", "ほ"]
        self.assertEqual(decoder.decode(np.eye(3)[[1, 1, 0, 1, 2]])[0], "ににほ")
        text, conf, rank = vote([dict(text="本", confidence=.99)]+[dict(text="日本語", confidence=.97)]*2)
        self.assertEqual(text, "日本語")
        self.assertLess(conf, 1)
        self.assertGreater(rank, 1)

    def test_tracker_same_frame_and_change(self):
        tr = Tracker(self.cfg, self.root)
        rng = np.random.default_rng(2)
        a, b = rng.integers(0, 255, (2, 32, 128), dtype=np.uint8)

        def item(gray, n, dx=0):
            obs = VisualObservation(-1, n, n*50, [.2+dx, .8, .5+dx, .9], (128, 32),
                                    (1, 1), .9, 4, 5, {}, "subtitle")
            return obs, gray, gray

        tr.update(0, [item(a, 0), item(b, 0)])
        for n in range(1, 8):
            tr.update(n*50, [item(a, n, .01)])
        tr.update(400, [item(rng.integers(0, 255, (32, 128), dtype=np.uint8), 8)])
        _, tracks = tr.finish()
        self.assertEqual(len(tracks), 3)
        self.assertEqual(len(tracks[0].representatives), 5)

    def test_multiline_and_repeated_words(self):
        boxes = [[.2, .70, .7, .78], [.2, .8, .7, .88]]
        obs = [observation(i, t, box) for i, (t, box) in enumerate(
            [(100, boxes[0]), (100, boxes[1]), (1200, boxes[0])])]
        tracks = [track(i, [o]) for i, o in enumerate(obs)]
        classify(tracks, obs)
        m = match_events_to_tracks(self.events, tracks, obs, {}, self.cfg, self.styles)
        self.assertEqual(m[0]["track_ids"], [0, 1])
        self.assertEqual(m[1]["track_ids"], [2])
        self.assertEqual(event_box(self.events[0], match(PINK, (0, 1, 2)), obs)[0], [.2, .7, .7, .88])
        self.events[1].start_ms = 0
        self.events[1].end_ms = 1000
        m = match_events_to_tracks(self.events, tracks, obs, {}, self.cfg, self.styles)
        self.assertEqual(sorted(len(x["track_ids"]) for x in m.values()), [1, 1])

    def test_manual_collision_and_speech(self):
        self.events[1].start_ms = 0
        self.events[1].text = r"{\an2\pos(960,851)}固定"
        obs = [observation(0, 300, [.4, .8, .6, .88])]
        decisions = {i: {"target": TEMPLATE} for i in range(2)}
        p = position_subtitles(self.cfg, self.ass, {0: "字幕", 1: self.events[1].text},
                               {0: match(PINK)}, obs, self.styles, decisions)
        self.assertEqual(p[1]["tag"], "")
        self.assertTrue(p[0]["tag"])
        self.assertLessEqual(p[0]["bbox"][3], p[1]["bbox"][1])
        self.assertIsNone(event_box(self.events[0], {}, obs)[0])

    def test_center_and_reuse_coordinates_without_redundant_alignment(self):
        obs = [observation(0, 300, [.23, .76, .41, .85]),
               observation(1, 1300, [.59, .80, .77, .89])]
        matches = {i: match(PINK, [i]) for i in range(2)}
        decisions = {i: {"target": TEMPLATE} for i in range(2)}
        texts = {0: "字幕", 1: "旁白"}
        p = position_subtitles(self.cfg, self.ass, texts, matches, obs, self.styles, decisions)
        self.assertEqual(p[0]["anchor"], (2, 960, 808))
        self.assertEqual(p[0]["tag"], r"{\pos(960,808)}")
        self.assertEqual(p[1]["tag"], p[0]["tag"])

        # Distinct off-center boxes can reuse x, but only within the configured tolerance.
        obs[0]["bbox"] = [.10, .76, .20, .85]
        obs[1]["bbox"] = [.14, .80, .24, .89]
        p = position_subtitles(self.cfg, self.ass, texts, matches, obs, self.styles, decisions)
        self.assertEqual(p[0]["anchor"], (2, 326, 808))
        self.assertEqual(p[1]["tag"], p[0]["tag"])
        self.cfg.positioning_x_tolerance = .02
        p = position_subtitles(self.cfg, self.ass, texts, matches, obs, self.styles, decisions)
        self.assertNotEqual(p[0]["anchor"][1], p[1]["anchor"][1])

    def test_horizontal_growth_can_share_a_stable_row(self):
        obs = [observation(0, 300, [.35, .80, .55, .88]),
               observation(1, 700, [.35, .80, .69, .88]),
               observation(2, 1300, [.45, .76, .55, .84])]
        p = position_subtitles(self.cfg, self.ass, {0: "字幕", 1: "旁白"},
                               {0: match(PINK, [0, 1]), 1: match(PINK, [2])}, obs, self.styles,
                               {i: {"target": TEMPLATE} for i in range(2)})
        self.assertTrue(p[0]["moving"])
        self.assertEqual(p[0]["anchor"], p[1]["anchor"])

    def test_card_obstacles_apply_only_on_observed_frames(self):
        obs = [observation(0, 300, [.4, .80, .6, .88]),
               observation(1, 1300, [.4, .80, .6, .88]),
               dict(observation(2, 300, [.3, .60, .7, .79]), visual_type="card")]
        p = position_subtitles(self.cfg, self.ass, {0: "字幕", 1: "旁白"},
                               {0: match(PINK, [0]), 1: match(PINK, [1])}, obs, self.styles,
                               {i: {"target": TEMPLATE} for i in range(2)})
        self.assertLess(p[0]["bbox"][3], .60*1080)
        self.assertEqual(p[1]["anchor"], (2, 960, 851))

    def test_alignment_follows_effective_style_and_force_writeback(self):
        from dataclasses import replace
        from positioning import apply_positions

        self.load(events=EVENTS.replace("2,,foo", r"2,{\an8\pos(100,50)\bord3}字幕,foo"))
        self.cfg.force_positioning = True
        obs = [observation(0, 300, [.4, .8, .6, .88]),
               observation(1, 1300, [.4, .05, .6, .14])]
        texts = {0: self.events[0].text, 1: "顶部"}
        matches = {i: match(PINK, [i]) for i in range(2)}
        decisions = {i: {"target": TEMPLATE} for i in range(2)}
        p = position_subtitles(self.cfg, self.ass, texts, matches, obs, self.styles, decisions)
        self.assertTrue(p[0]["tag"].startswith(r"{\pos("))
        self.assertTrue(p[1]["tag"].startswith(r"{\an8\pos("))
        write_ass(self.ass, self.output, apply_positions(texts, p), force_positioning=True)
        self.assertEqual(parse_ass(self.output).events[0].text, p[0]["tag"] + r"{\bord3}字幕")
        self.styles["top"] = replace(self.styles[TEMPLATE], name="top", alignment=8)
        decisions = {i: {"target": "top"} for i in range(2)}
        p = position_subtitles(self.cfg, self.ass, texts, matches, obs, self.styles, decisions)
        self.assertTrue(p[0]["tag"].startswith(r"{\an2\pos("))
        self.assertTrue(p[1]["tag"].startswith(r"{\pos("))

    def test_no_network_and_cache(self):
        video = self.root/"fake.mp4"
        video.write_bytes(b"video")
        cfg = Config(video_path=str(video), ass_path=str(self.source), work_dir=str(self.root),
                     output_path=str(self.output), api_key="", enable_translate=False, enable_asr=False,
                     enable_positioning=True)
        cfg.ocr_model_dir = str(self.root)
        obs = [observation(0, 300, [.4, .8, .6, .88])]
        obs[0]["crop"] = None
        tracks = [track(0, obs)]
        with patch("ocr.pipeline._scan", return_value=(obs, tracks)) as scan, \
             patch("ocr.pipeline._recognize", return_value=([], tracks)) as rec, \
             patch("translate.client.build_client", side_effect=AssertionError), \
             patch("socket.socket.connect", side_effect=AssertionError), patch("color.calibration.calibrate"):
            build_pipeline(cfg)
            first = parse_ass(self.output).events[0].text
            self.assertIn("日本語", first)
            cfg.positioning_gap = .04
            build_pipeline(cfg)
            self.assertNotEqual(parse_ass(self.output).events[0].text, first)
            cfg.color_min_confidence = .9
            build_pipeline(cfg)
            self.assertEqual((scan.call_count, rec.call_count), (1, 1))
            (self.root/"rec.onnx").write_bytes(b"changed")
            build_pipeline(cfg)
            self.assertEqual((scan.call_count, rec.call_count), (1, 2))
            video.write_bytes(b"changed")
            build_pipeline(cfg)
            self.assertEqual((scan.call_count, rec.call_count), (2, 3))
            stats = json.loads((self.root/"quality_report.json").read_text("utf8"))["stats"]
            self.assertEqual(stats["cross_window"], 0)

    def test_position_and_color_config_switches(self):
        config_file = self.root/"options.json"
        obs = [observation(i, t, [.4, .8, .6, .88]) for i, t in enumerate((200, 700))]
        for o in obs:
            o["crop"] = None
            o["color"].update(fill=PINK, outline=[12, 120, 240], outline_confidence=.96)
        tracks = [track(0, obs)]
        args = ["--config", str(config_file), "--ass", str(self.source), "--out", str(self.output),
                "--work-dir", str(self.root), "--video", str(self.root/"fake.mp4"),
                "--ocr", "--ocr-backend", "local", "--no-asr", "--no-translate"]
        with patch("main.setup_logging"), patch("color.calibration.calibrate"), \
             patch("ocr.pipeline._scan", return_value=(obs, tracks)), \
             patch("ocr.pipeline._recognize", return_value=([], tracks)) as recognize:
            for position, color in [(True, True), (False, True), (True, False), (False, False)]:
                with self.subTest(position=position, color=color):
                    config_file.write_text(json.dumps(dict(enable_positioning=position,
                                                           enable_color_correction=color)), encoding="utf8")
                    self.assertEqual(main(args), 0)
                    result = parse_ass(self.output)
                    self.assertEqual(r"\pos(" in result.events[0].text, position)
                    self.assertNotIn(r"\3c", result.events[0].text)
                    self.assertEqual(result.events[0].style != TEMPLATE, color)
                    self.assertEqual(parse_styles(result)[result.events[0].style].outline,
                                     (12, 120, 240) if color else self.styles[TEMPLATE].outline)
                    self.assertEqual(len(parse_styles(result)), 1 + int(color))
            self.assertEqual(main(args + ["--positioning", "--color-correction"]), 0)
            event = parse_ass(self.output).events[0]
            self.assertIn(r"\pos(", event.text)
            self.assertNotEqual(event.style, TEMPLATE)
            recognize.assert_called_once()

    def test_same_words_simultaneous_colors(self):
        line = "Style: abc,&H00B39AF9,粉#正文#1,090,Resource Han Rounded CN,&H00202A34,140\n"
        self.load(line)
        self.events[0].style = "粉#正文#1"
        self.events[1].start_ms, self.events[1].end_ms = 0, 1000
        obs = [observation(0, 500, [.1, .8, .4, .9], [5, 200, 199]),
               observation(1, 500, [.6, .8, .9, .9], PINK)]
        tracks = [track(i, [o]) for i, o in enumerate(obs)]
        classify(tracks, obs)
        m = match_events_to_tracks(self.events, tracks, obs, {}, self.cfg, self.styles)
        self.assertEqual(m[0]["track_ids"], [1])
        self.assertEqual(m[1]["track_ids"], [0])

    def test_protected_effects_and_top_position(self):
        from positioning import apply_positions
        obs = [observation(0, 300, [.02, .06, .23, .15])]
        decisions = {i: {"target": TEMPLATE} for i in range(2)}
        for manual in (r"{\move(2,3,10,20)}字", r"{\t(0,200,\fs100)}字", r"{\r}字", r"{\an8}字"):
            texts = {0: manual, 1: "語音"}
            p = position_subtitles(self.cfg, self.ass, texts, {0: match(PINK)}, obs,
                                   self.styles, decisions)
            self.assertEqual(apply_positions(texts, p), texts)
        texts = {0: "字", 1: "語音"}
        p = position_subtitles(self.cfg, self.ass, texts, {0: match(PINK)}, obs,
                               self.styles, decisions)
        self.assertEqual(p[0]["anchor"][0], 8)
        self.assertEqual(p[1]["tag"], "")

    def test_conflicting_name_and_template_fallback(self):
        self.load("Style: abc,&H00000000,自动_F99AB3#正文#1,80,Other,&H00202A34,100\n")
        self.cfg.color_template_style = "未定义#正文#2"
        d, g, _ = decide(self.events, {0: match(PINK)}, self.styles, self.cfg)
        self.assertEqual(d[0]["target"], "自动_F99AB3_2#正文#1")
        self.assertEqual(g[0]["template"], TEMPLATE)
        self.load("Style: abc,&H00000000,未定义#正文#3,80,Other,&H00202A34,100\n")
        d, g, _ = decide(self.events, {0: match(PINK)}, self.styles, self.cfg)
        self.assertTrue(d[0]["review"])
        self.assertEqual(g, [])

    def test_real_local_inference_without_network_when_models_ready(self):
        if not all(Path(p).exists() for p in ("sample.mp4", "sample.ass", "models/ocr/det.onnx",
                                               "models/ocr/rec.onnx")):
            self.skipTest("需要本地 sample 素材和 ONNX 权重")
        sample = parse_ass("sample.ass")
        self.source.write_text("".join(sample.lines[:sample.events[0].line_index+1]), encoding="utf8")
        cfg = Config(video_path="sample.mp4", ass_path=str(self.source), work_dir=str(self.root),
                     output_path=str(self.output), api_key="", enable_translate=False,
                     enable_asr=False, enable_positioning=True)
        cfg.ocr_backend, cfg.ocr_device = "local", "cpu"
        with patch("socket.socket.connect", side_effect=AssertionError), \
             patch("translate.client.chat_completion", side_effect=AssertionError):
            build_pipeline(cfg)
        self.assertIn(r"\pos(", parse_ass(self.output).events[0].text)
        self.assertTrue((self.root/"track_colors.json").exists())

    def test_ellipsis_requires_three_solid_dots(self):
        from align.postprocess import _three_dots
        crop = np.zeros((40, 120, 3), np.uint8)
        for x in (16, 52, 88):
            crop[12:28, x:x+16] = 240
        self.assertTrue(_three_dots(crop))
        crop[12:28, 52:68] = 0
        self.assertFalse(_three_dots(crop))

    def test_llm_translation_uses_final_text_and_preserves_effects(self):
        self.load(events=EVENTS.replace("2,,foo", r"2,{\pos(300,210)}日本語,foo")
                  .replace("2,,bar", r"2,{\k30}歌,bar"))
        cfg = Config(video_path=str(self.root/"none"), ass_path=str(self.source),
                     output_path=str(self.output), work_dir=str(self.root),
                     enable_asr=False, enable_ocr=False, enable_translate=True, enable_positioning=True)
        with patch("translate.translator.Translator") as translator:
            translator.return_value.translate.return_value = {0: "中文"}
            build_pipeline(cfg)
            translator.return_value.translate.assert_called_once()
        events = parse_ass(self.output).events
        self.assertEqual(events[0].text, r"{\pos(300,210)}中文")
        self.assertEqual(events[1].text, r"{\k30}歌")

    def test_missing_model_no_implicit_fallback(self):
        from ocr.runtime import Model
        with patch("translate.client.build_client", side_effect=AssertionError):
            with self.assertRaisesRegex(FileNotFoundError, "det.onnx"):
                Model(self.root/"det.onnx", "auto")
