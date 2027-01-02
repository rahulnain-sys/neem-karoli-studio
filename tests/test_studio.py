"""python -m unittest discover tests   (no models or rendering needed)"""
import glob, os, sys, tempfile, types, unittest
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio import actor, compose, director, hindi, library, music, pipeline, review, text, voice


class Hindi(unittest.TestCase):
    def test_schwa_deletion(self):
        self.assertIsNone(hindi.syllables("राम")[-1][1])
        self.assertIsNone(hindi.syllables("करता")[1][1])
        self.assertEqual(hindi.syllables("करौली")[1][1], "O")

    def test_lips_close_on_labials(self):
        self.assertEqual(hindi.phones("बाबा")[0][0], "rest")
        self.assertEqual(hindi.phones("बाबा")[1][0], "a3")
        self.assertEqual(hindi.phones("लोग")[1][0], "o2")


class Align(unittest.TestCase):
    def test_finds_the_pause_between_words(self):
        sr = voice.SR
        t = np.arange(int(.45*sr))/sr
        v = sum(np.sin(2*np.pi*f*t)/k for k, f in enumerate((140, 700, 1200), 1))*np.hanning(len(t))*.3
        a = np.concatenate([v, np.zeros(int(.4*sr)), v]).astype(np.float32)
        w, p = voice.align(a, "आ, आ")
        self.assertEqual(len(w), 2)
        self.assertGreater(w[1][1]-w[0][2], .25)
        self.assertAlmostEqual(p[-1][2], len(a)/sr, delta=.05)

    def test_times_are_ordered(self):
        a = np.random.default_rng(0).normal(0, .1, voice.SR*2).astype(np.float32)
        w, _ = voice.align(a, "राम नाम सबसे प्यारा")
        for x, y in zip(w, w[1:]):
            self.assertLessEqual(x[2], y[1]+1e-6)


class Lips(unittest.TestCase):
    def test_silence_is_closed_and_vowel_is_open(self):
        m = actor.mouth_track([("rest", 0, .5), ("a3", .5, 1.0)], 1.0, 30)
        self.assertEqual(m[5][0], "rest")
        self.assertEqual(m[22][0], "a3")


class Scripts(unittest.TestCase):
    def test_library_is_valid(self):
        for p in glob.glob(os.path.join(pipeline.ROOT, "content", "episodes", "*.yaml")):
            pipeline.load(p)

    def test_bad_script_is_reported(self):
        bad = dict(title="x", type="gyan", hook="x", description="x",
                   shots=[dict(place="moon", take="sit_back", lines=["सन 1964 में"])])
        msg = " ".join(pipeline.validate(bad))
        for k in ("moon", "Devanagari", "on screen"):
            self.assertIn(k, msg)

    def test_gyan_shows_only_baba(self):
        who = next(iter(compose.cast_info()))
        bad = dict(title="x", type="gyan", hook="x", description="x",
                   shots=[dict(place="van_dhara.a", lines=["राम"]), dict(place="van_dhara.b", take="front", cast=[dict(name=who)], lines=["राम"]),
                          dict(place="van_dhara.b", take="left", lines=["राम"])])
        msg = " ".join(pipeline.validate(bad))
        for k in ("shot 1: Baba must be on screen", "shot 2: a gyan video shows Baba, and only Baba", "van_dhara.b is used twice"):
            self.assertIn(k, msg)

    def test_people_do_not_slide(self):
        shot = lambda who, **k: dict(title="x", type="story", hook="x", description="x",
                                     shots=[dict(place="van_dhara.a", cast=[dict(name=who, dist=5, **k)], lines=["राम"])])
        self.assertIn("yatri would slide", " ".join(pipeline.validate(shot("yatri", to_dist=3))))
        self.assertNotIn("slide", " ".join(pipeline.validate(shot("yatri"))+pipeline.validate(shot("rail", to_dist=3))))

    def test_caption_groups_cover_every_word_once(self):
        w = [(x, 0, 0) for x in "एक बार की बात है, बाबा नीम करौली महाराज बैठे थे।".split()]
        g = pipeline.groups(w)
        self.assertEqual([i for q in g for i in q], list(range(len(w))))


class Director(unittest.TestCase):
    def setUp(self):
        self.real, director.LEDGER = director.LEDGER, os.path.join(tempfile.mkdtemp(), "usage.json")

    def tearDown(self):
        director.LEDGER = self.real

    def ep(self, i, n=9, **k):
        return dict(id=f"t{i}", type="story", shots=[dict(find=["forest"], lines=["राम"], **k) for _ in range(n)])

    def test_no_view_repeats_inside_a_video(self):
        v = director.cast(self.ep(1, 14))
        self.assertEqual(len(v), len(set(v)))

    def test_next_video_uses_fresh_views(self):
        a = director.cast(self.ep(1))
        director.remember("t1", a)
        b = director.cast(self.ep(2))
        self.assertFalse(set(a) & set(b))

    def test_rerender_keeps_its_pictures(self):
        a = director.cast(self.ep(1))
        director.remember("t1", a)
        director.remember("t2", director.cast(self.ep(2)))
        self.assertEqual(a, director.cast(self.ep(1)))

    def test_views_from_earlier_videos_are_reported(self):
        director.remember("90-old", ["dham.a", "ghat.b"])
        self.assertEqual(director.seen_before("91-new", ["ghat.c", "ghat.b"]), [(2, "ghat.b", "90-old")])
        self.assertEqual(director.seen_before("90-old", ["ghat.b"]), [])

    def test_whole_library_of_scripts_has_unique_views(self):
        for p in glob.glob(os.path.join(pipeline.ROOT, "content", "episodes", "*.yaml")):
            v = director.cast(pipeline.load(p), fixed=[])
            self.assertEqual(len(v), len(set(v)), p)

    def test_camera_angle_changes_every_shot(self):
        t = director.takes(self.ep(3, 12, take="talk"))
        self.assertTrue(all(a != b for a, b in zip(t, t[1:])))


class Light(unittest.TestCase):
    def test_tone_curve_round_trip(self):
        x = np.arange(12, 246, dtype=np.uint8)
        y = library.to_display(library.to_light(x))
        self.assertLess(np.abs(y-x/255).max(), .012)

    def test_people_never_stand_in_water(self):
        self.assertFalse(director.stands("jheel_din.a"))
        self.assertTrue(director.stands("upvan.b"))

    def test_sun_side_gets_more_light(self):
        for r in library.places():
            for v in library.places()[r]["views"]:
                q = library.info(f"{r}.{v}")
                if "lights" not in q and q["light"]["sun"] > .9 and 30 < abs(q["light"]["sun_az"]) < 150 and not {"night", "mist", "cloudy"} & set(q["tags"]):
                    L = library.light_for(f"{r}.{v}").mean(1)
                    right = L[1]+L[4]-L[0]-L[3]
                    self.assertEqual(right > 0, q["light"]["sun_az"] > 0, f"{r}.{v}")


class Camera(unittest.TestCase):
    """A dark bell hangs in front of a bright sky with a dark hill far away."""
    def plate(self, **info):
        w, h = compose.W+108, compose.H+192
        y, x = np.mgrid[:h, :w]
        bell, hill = np.hypot(x-w/2, y-600) < 150, y > 1500
        P = types.SimpleNamespace(w=w, h=h, f=1800, wet=False, green=False, glow=None, info=dict(info))
        P.pic = np.where((bell | hill)[..., None], 40, 200).astype(np.uint8).repeat(3, 2)
        near, sky = np.where(bell, .9, 0).astype(np.float32), (~(bell | hill)).astype(np.float32)
        third = lambda m: cv2.resize(m, (w//3, h//3), interpolation=cv2.INTER_AREA)
        P.near, P.solid, P.sky, P.sky_in = near, library.layers(third(near)), sky, sky
        P.airy = bool(info.get("clouds"))
        return P

    def bell(self, P, move, q, t=3.0):
        cam = compose.Cam(move, q, t, 1)
        im = compose.background(P, cam, t)[0][:1300, :, 1] < .45
        ys, xs = np.where(im)
        return im.sum(), np.ptp(xs)+1, np.ptp(ys)+1

    def test_things_keep_their_shape_when_the_camera_moves(self):
        P = self.plate()
        for move in ("push", "up", "right"):
            a, w, h = self.bell(P, move, .95)
            self.assertAlmostEqual(w/h, 1, delta=.02, msg=move)
            self.assertAlmostEqual(a/(np.pi*w*h/4), 1, delta=.02, msg=move)

    def test_drifting_clouds_do_not_smear_what_stands_before_them(self):
        P = self.plate(clouds=1)
        for t in (1.0, 4.0, 9.0):
            a, w, h = self.bell(P, "still", .5, t)
            self.assertAlmostEqual(a/(np.pi*w*h/4), 1, delta=.02, msg=t)

    def test_stars_do_not_drift(self):
        P, Q = self.plate(clouds=None, tags=["night", "stars"]), self.plate()
        P.airy = True
        del P.info["clouds"]
        cam = compose.Cam("still", .5, 4.0, 1)
        self.assertTrue(np.array_equal(compose.background(P, cam, 4.0)[0], compose.background(Q, cam, 4.0)[0]))


class Cover(unittest.TestCase):
    def test_moment_has_open_eyes_and_quiet_lips(self):
        talk, rest = ("a3", "a3", 0.0), ("rest", "smile", .4)
        s = dict(t0=10.0, dur=100/24, blinks=[1.0 if 60 <= j < 66 else 0.0 for j in range(103)],
                 mouths=[rest if 50 <= j < 54 or 60 <= j < 70 else talk for j in range(103)])
        j = round((pipeline.calm(s)-10)*24)
        self.assertTrue(50 <= j < 54 or 66 <= j < 70, j)


class Look(unittest.TestCase):
    def test_captions_fit_the_frame(self):
        c = text.caption(("परेशान", "क्यों", "है", "बेटा?"), 1)
        self.assertEqual(c.shape[1], 1080)
        self.assertLess(c[:, :20, 3].max(), .05)

    def test_music_is_clean(self):
        for r in music.RAGAS:
            m = music.score(8, r)
            self.assertEqual(len(m), 8*music.SR)
            self.assertTrue(np.isfinite(m).all() and np.abs(m).max() <= 1)


class Review(unittest.TestCase):
    def setUp(self):
        self.change, self.bright = np.full(239, 1.0), np.full(240, 90.0)

    def test_a_smooth_video_passes(self):
        self.assertEqual(review.faults(self.change, self.bright, [0, 5], 24), [])

    def test_a_jump_is_found_but_a_cut_is_fine(self):
        self.change[int(5*24)] = 30                                # exactly at the cut
        self.assertEqual(review.faults(self.change, self.bright, [0, 5], 24), [])
        self.change[int(8*24)] = 30
        self.assertIn("jumps at 8.0s", review.faults(self.change, self.bright, [0, 5], 24)[0])

    def test_strobing_is_found(self):
        for i in range(5):
            self.bright[168+i*5:170+i*5] = 160
        self.assertTrue(any("flashes" in f for f in review.faults(self.change, self.bright, [0], 24)))


if __name__ == "__main__":
    unittest.main()
