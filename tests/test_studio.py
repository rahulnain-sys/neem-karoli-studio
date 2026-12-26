"""python -m unittest discover tests   (no models or rendering needed)"""
import glob, os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from studio import actor, hindi, music, pipeline, text, voice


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
                   shots=[dict(scene="moon", take="side", lines=["सन 1964 में"])])
        msg = " ".join(pipeline.validate(bad))
        for k in ("moon", "Devanagari", "on screen"):
            self.assertIn(k, msg)

    def test_gyan_shows_only_baba(self):
        bad = dict(title="x", type="gyan", hook="x", description="x",
                   shots=[dict(scene="veranda", lines=["राम"]), dict(scene="veranda", take="mid", sprites=[dict(name="cook", h=9)], lines=["राम"]),
                          dict(scene="river", take="wide", lines=["राम"])])
        msg = " ".join(pipeline.validate(bad))
        for k in ("shot 1: Baba must be on screen", "shot 2: a gyan video shows only Baba", "shot 3: river has water in front"):
            self.assertIn(k, msg)

    def test_caption_groups_cover_every_word_once(self):
        w = [(x, 0, 0) for x in "एक बार की बात है, बाबा नीम करौली महाराज बैठे थे।".split()]
        g = pipeline.groups(w)
        self.assertEqual([i for q in g for i in q], list(range(len(w))))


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


if __name__ == "__main__":
    unittest.main()
