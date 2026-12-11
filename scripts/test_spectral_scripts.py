#!/usr/bin/env python3
"""CPU-only tests for calibrate_spectral_tracing.py and bench_spectral_tracing.py."""
from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import bench_spectral_tracing as bench  # noqa: E402
import calibrate_spectral_tracing as cal  # noqa: E402

REPO = HERE.parent
CANON = REPO / "docs" / "calibration" / "canonical_scenes.md"


class GeometryAndMath(unittest.TestCase):
    def test_size_for_side_720p(self):
        self.assertEqual(cal.size_for_side(30, 46, 80, 2), (30, 52))
        self.assertEqual(cal.size_for_side(38, 46, 80, 2), (38, 66))
        self.assertEqual(cal.size_for_side(46, 46, 80, 2), (46, 80))

    def test_size_for_side_even_and_portrait(self):
        for n in range(30, 47, 2):
            h, w = cal.size_for_side(n, 46, 80, 2)
            self.assertEqual((h % 2, w % 2), (0, 0))
            self.assertEqual(h, n)
        h, w = cal.size_for_side(30, 80, 46, 2)  # portrait: shorter edge is w
        self.assertEqual((w, h), (30, 52))

    def test_snr_gain(self):
        self.assertAlmostEqual(cal.snr_gain(0.5), 1.0)
        self.assertGreater(cal.snr_gain(0.2), cal.snr_gain(0.8))
        self.assertAlmostEqual(cal.snr_gain(0.25), 9.0)

    def test_noise_floor_edges(self):
        self.assertEqual(cal.noise_floor(1.0, 0.01), math.inf)
        self.assertEqual(cal.noise_floor(1.5, 0.01), math.inf)
        self.assertEqual(cal.noise_floor(0.0, 0.01), 0.0)
        self.assertEqual(cal.noise_floor(-0.1, 0.01), 0.0)

    def test_transition_time_exact_eq2(self):
        p, d = 0.3, 0.01
        self.assertAlmostEqual(cal.transition_time(p, d), 1.0 / (1.0 + math.sqrt(d / (p * (1.0 + p - d)))), places=15)
        with self.assertRaises(ValueError):
            cal.transition_time(1.0, 1.0)
        with self.assertRaises(ValueError):
            cal.transition_time(1.0, 0.0)

    def test_noise_floor_inverts_transition_time(self):
        for delta in (0.005, 0.01, 0.02, 0.3):
            for p in np.logspace(-4, 3, 57):
                t = cal.transition_time(float(p), delta)
                self.assertLess(abs(cal.noise_floor(t, delta) - p) / p, 1e-10, (p, delta))
                self.assertLess(abs(cal.noise_floor(t, delta) - p), 1e-10 * max(1.0, p))

    def test_ring_powers_parseval(self):
        rng = np.random.default_rng(1)
        z = rng.standard_normal((3, 2, 16, 24))
        p = cal.ring_powers(z)
        ring = cal.ring_index(16, 24)
        cnt = np.bincount(ring.ravel())
        # orthonormal FFT: sum over all frequencies of mean power == mean of z^2 * H*W
        self.assertAlmostEqual(float((p * cnt).sum()), float((z**2).mean() * 16 * 24), places=6)

    def test_ring_powers_single_frequency(self):
        h = w = 32
        x = np.arange(w)[None, :].repeat(h, 0)
        z = np.cos(2 * np.pi * 5 * x / w)[None, None]
        p = cal.ring_powers(z)
        self.assertEqual(int(np.argmax(p)), 5)
        self.assertLess(p[:5].sum() + p[6:].sum(), 1e-12)

    def test_ring_powers_image_equals_video_t1(self):
        z = np.random.default_rng(2).standard_normal((4, 12, 20))
        np.testing.assert_allclose(cal.ring_powers(z), cal.ring_powers(z[:, None]))

    def test_ring_inner_cross_term(self):
        rng = np.random.default_rng(3)
        a, b = rng.standard_normal((2, 2, 2, 16, 16))
        lhs = cal.ring_inner(a + b)
        rhs = cal.ring_inner(a) + cal.ring_inner(b) + 2 * cal.ring_inner(a, b)
        np.testing.assert_allclose(lhs, rhs, atol=1e-10)

    def test_fit_ell_recovers_ordering(self):
        rng = np.random.default_rng(4)
        n, r = 400, 20
        lw = np.log(np.arange(1, r + 1))
        fitted = {}
        for true_ell in (0.3, 3.0):
            chol = np.linalg.cholesky(np.exp(-np.abs(lw[:, None] - lw[None, :]) / true_ell) + 1e-9 * np.eye(r))
            with np.errstate(all="ignore"):  # macOS Accelerate raises spurious FP flags
                logp = rng.standard_normal((n, r)) @ chol.T
            ell = cal.fit_ell(np.pad(logp, ((0, 0), (1, 0))), r)  # column index = ring omega
            self.assertTrue(np.all(ell > 0))
            fitted[true_ell] = ell[r]
        self.assertGreater(fitted[3.0], fitted[0.3])


class SelfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / "calib.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cal.main(["--self-test", "-o", str(cls.path)])
        cls.rc, cls.stdout = rc, buf.getvalue()
        cls.calib = json.loads(cls.path.read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exit_and_output(self):
        self.assertEqual(self.rc, 0)
        self.assertIn("self-test: OK", self.stdout)

    def test_schema(self):
        c = self.calib
        self.assertEqual(cal.validate_calib(c), [])
        self.assertEqual(c["version"], 1)
        self.assertEqual((c["full_h"], c["full_w"], c["full_side"], c["delta_step"]), (46, 80, 46, 2))
        self.assertEqual(c["num_samples"], 64)
        n = len(c["m_omega"])
        for k in ("sigma_omega", "eps_omega", "ell"):
            self.assertEqual(len(c[k]), n)
            self.assertTrue(np.all(np.isfinite(c[k])))

    def test_positive_ell_sigma(self):
        self.assertTrue(all(v > 0 for v in self.calib["ell"]))
        self.assertTrue(all(v > 0 for v in self.calib["sigma_omega"]))

    def test_sides_monotonic_and_spd(self):
        sides = self.calib["sides"]
        self.assertEqual([s["side"] for s in sides], list(range(30, 47, 2)))
        for s in sides:
            nr = len(s["w_rings"])
            self.assertEqual(len(s["a"]), nr)
            self.assertEqual(len(s["lambda"]), nr)
            self.assertEqual((s["h"], s["w"]), cal.size_for_side(s["side"], 46, 80, 2))
            self.assertGreaterEqual(min(s["lambda"]), cal.LAMBDA_MIN)
            np.linalg.cholesky(np.array(s["r_cov"]).reshape(nr, nr))
        self.assertTrue(all(sides[i]["w_rings"][-1] <= sides[i + 1]["w_rings"][-1] + 1 for i in range(len(sides) - 1)))

    def test_full_side_is_identity(self):
        s = self.calib["sides"][-1]
        np.testing.assert_allclose(s["lambda"], 1.0, atol=1e-9)
        np.testing.assert_allclose(s["a"], 0.0, atol=1e-9)

    def test_validator_rejects_corruption(self):
        bad = json.loads(json.dumps(self.calib))
        bad["sides"][0]["r_cov"][0] = -1.0
        self.assertTrue(cal.validate_calib(bad))
        bad = json.loads(json.dumps(self.calib))
        del bad["ell"]
        self.assertTrue(cal.validate_calib(bad))


class Algorithm1(unittest.TestCase):
    def test_high_power_expands_earlier_than_low_power(self):
        rng = np.random.default_rng(7)
        c, t, fh, fw = 8, 2, 46, 80
        sides = [n for n in cal.candidate_sides(30, 46, 2) if n != 46]
        recs, lat = [], []
        for _ in range(24):
            z, _, _ = cal.synth_latent(rng, c, t, fh, fw)
            u = cal.simulate_vae_roundtrip(z, rng)
            u2 = cal.simulate_vae_roundtrip(u, rng)
            coarse = {n: cal.simulate_coarse_encode(u, n, 46, *cal.size_for_side(n, fh, fw), rng) for n in sides}
            recs.append(cal.make_record(u, u2, coarse))
            lat.append(z)
        calib = cal.fit_calibration(recs, full_h=fh, full_w=fw)
        first = []
        for r in recs:
            by = {n: r[f"side_{n}"] for n in sides}
            by[46] = r["P"]
            trs = cal.plan_transitions(calib, by, 0.01)
            self.assertEqual(trs, sorted(trs, reverse=True))  # non-increasing in flow time
            first.append(trs[0])
        power = [cal.ring_powers(z)[23] for z in lat]
        hi, lo = int(np.argmax(power)), int(np.argmin(power))
        self.assertGreater(first[hi], first[lo])

    def test_transition_time_monotone_in_power(self):
        ts = [cal.transition_time(p, 0.01) for p in (1e-4, 1e-3, 1e-2, 1e-1, 1.0)]
        self.assertEqual(ts, sorted(ts))


class BenchDryRun(unittest.TestCase):
    def run_dry(self, *extra: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.main([*extra, "--dry-run"])
        self.assertEqual(rc, 0)
        return buf.getvalue()

    @unittest.skipUnless(CANON.exists(), "canonical_scenes.md missing")
    def test_all_presets(self):
        for name, (w, h, f) in {"pih3_720p": (1280, 736, 362), "pih3_1080p": (1920, 1088, 362),
                                "base16_720p": (1280, 736, 362), "h3image_2k": (2048, 2048, 1)}.items():
            out = self.run_dry("--preset", name, "--prompt-file", str(CANON))
            self.assertIn(f"--width {w} --height {h} --frames {f}", out, name)
            self.assertIn("--spectral-trace off", out)
            self.assertIn("--spectral-trace on --spectral-delta 0.01", out)
            self.assertIn("seed=1489", out)  # parsed from canonical scene 1, never invented
            self.assertIn("dry-run: nothing executed", out)

    @unittest.skipUnless(CANON.exists(), "canonical_scenes.md missing")
    def test_pih3_flags_and_schedules(self):
        out = self.run_dry("--preset", "pih3_720p", "--prompt-file", str(CANON))
        for needle in ("--steps 4", "--pih3-f1-audio on", "--quant attn=fp4", "--spark on --spark-topk 0.05 --spark-warmup 0",
                       "30x54@0,38x68@1,46x80@2", "32x56@0,46x80@2"):
            self.assertIn(needle, out)
        out = self.run_dry("--preset", "pih3_1080p", "--prompt-file", str(CANON), "--frames", "125")
        self.assertIn("--frames 125", out)
        self.assertIn("46x80@0,58x102@1,68x120@2", out)

    @unittest.skipUnless(CANON.exists(), "canonical_scenes.md missing")
    def test_spark_95pct_sparsity_keeps_top_5pct(self):
        out = self.run_dry("--preset", "pih3_720p", "--prompt-file", str(CANON))
        self.assertNotIn("--spark-topk 0.95", out)
        cmds = [ln for ln in out.splitlines() if " render " in ln]
        self.assertEqual(len(cmds), 4)
        self.assertTrue(all("--spark on --spark-topk 0.05 --spark-warmup 0" in ln for ln in cmds))
        self.assertEqual(bench.SPARK_TOPK, 0.05)

    @unittest.skipUnless(CANON.exists(), "canonical_scenes.md missing")
    def test_image_preset_has_no_fixed_arms(self):
        out = self.run_dry("--preset", "h3image_2k", "--prompt-file", str(CANON))
        self.assertIn("--audio none", out)
        self.assertNotIn("--spectral-schedule", out)

    @unittest.skipUnless(CANON.exists(), "canonical_scenes.md missing")
    def test_delta_sweep_and_base16_scaling(self):
        out = self.run_dry("--preset", "base16_720p", "--prompt-file", str(CANON), "--delta-sweep")
        for d in ("0.005", "0.01", "0.02"):
            self.assertIn(f"--spectral-delta {d}", out)
        self.assertIn("30x54@0,38x68@4,46x80@8", out)

    def test_case_json(self):
        with tempfile.TemporaryDirectory() as td:
            cj = Path(td) / "case.json"
            cj.write_text(json.dumps({"id": "demo case", "refs": ["a.png"],
                                      "clips_json": [{"prompt": "P", "seed": "77", "duration": "10"}]}))
            out = self.run_dry("--preset", "pih3_720p", "--case-json", str(cj), "--arms", "online")
            self.assertIn("seed=77", out)
            self.assertIn("--ref", out)
            self.assertNotIn("--spectral-schedule", out)

    def test_requires_real_inputs(self):
        with self.assertRaises(SystemExit):
            bench.main(["--preset", "pih3_720p", "--dry-run"])


TELA_LOG = """\
[tela] loading checkpoint minimax_h3_fl2va_pruned_int8_convrot.safetensors
[spectral] trace on delta=0.01 sides=30x52,38x66,46x80
[spectral] step 1 t=0.742 expand 30x52 -> 38x66
[spectral] step 2 t=0.511 expand 38x66 -> 46x80
[tela:perf] qkv_chunk=OFF(rows<=32k) quant_norm=ON enc=1.42s dit=0.85s vae=0.21s total=2.55s
[tela:perf:warn] text_evictions=1 (text_encoder evicted after encode_prompt)
"""


class LogParserAndTable(unittest.TestCase):
    def test_parse_log(self):
        r = bench.parse_tela_log(TELA_LOG)
        self.assertEqual(r["stages"], {"enc": 1.42, "dit": 0.85, "vae": 0.21, "total": 2.55})
        self.assertEqual(r["dit_s"], 0.85)
        self.assertEqual(len(r["spectral_lines"]), 3)
        self.assertEqual(r["transitions"], [
            {"from": "30x52", "to": "38x66", "step": 1, "t": 0.742},
            {"from": "38x66", "to": "46x80", "step": 2, "t": 0.511}])

    def test_parse_cpp_log_line(self):
        line = "[spectral] step=0 30x52->38x66 r=1.268 tv=0.9231->0.9383 ta=0.8000"
        r = bench.parse_tela_log(line + "\n")
        self.assertEqual(r["transitions"], [{"from": "30x52", "to": "38x66", "step": 0, "t": 0.9383}])
        single = bench.parse_tela_log("[spectral] step=2 38x66->46x80 r=1.1 tv=0.5000 ta=0.4\n")
        self.assertEqual(single["transitions"][0]["t"], 0.5)

    def test_parse_unbracketed_cpp_log_line(self):
        line = "spectral step=0 30x52->38x66 r=1.268 tv=0.9231->0.9383 ta=0.8000"
        r = bench.parse_tela_log(line + "\n")
        self.assertEqual(r["spectral_lines"], [line])
        self.assertEqual(r["transitions"], [{"from": "30x52", "to": "38x66", "step": 0, "t": 0.9383}])
        self.assertEqual(bench.parse_tela_log("respectral step=1 1x2->3x4\n")["transitions"], [])

    def test_parse_empty_log(self):
        r = bench.parse_tela_log("nothing here\n")
        self.assertEqual((r["transitions"], r["dit_s"]), ([], None))

    def test_markdown_table(self):
        res = [
            {"arm": "base", "wall_s": 100.0, "dit_s": 80.0, "transitions": [], "lap_sharpness": 120.5,
             "acut_half": 0.0123, "psnr_vs_base": None, "audio_rms_db": -20.0},
            {"arm": "fixed_a", "wall_s": 80.0, "dit_s": 60.0,
             "transitions": [{"from": "30x52", "to": "38x66", "step": 1, "t": 0.7}],
             "lap_sharpness": 118.0, "acut_half": 0.0119, "psnr_vs_base": 31.2345, "audio_rms_db": -20.1},
        ]
        md = bench.markdown_table(res).splitlines()
        self.assertEqual(len(md), 4)
        self.assertTrue(md[0].startswith("| arm | wall_s | dit_s | speedup"))
        self.assertIn("1.00x", md[2])
        self.assertIn("1.25x", md[3])
        self.assertIn("38x66@1", md[3])
        self.assertIn("31.23", md[3])
        self.assertEqual({row.count("|") for row in md}, {md[0].count("|")})


class Metrics(unittest.TestCase):
    def test_metrics_on_synthetic_image(self):
        try:
            from PIL import Image
        except ImportError:
            try:
                import cv2
            except ImportError:
                self.skipTest("needs PIL or cv2 to write PNGs")
            Image = None

        rng = np.random.default_rng(5)
        sharp = (rng.random((96, 128, 3)) * 255).astype(np.uint8)
        kernel = np.exp(-0.5 * (np.arange(-9, 10) / 3.0) ** 2)
        kernel /= kernel.sum()
        blur = sharp.astype(np.float64)
        for axis in (0, 1):
            blur = np.apply_along_axis(lambda v: np.convolve(np.pad(v, 9, mode="reflect"), kernel, "valid"), axis, blur)
        blur = blur.round().astype(np.uint8)
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "sharp.png", Path(td) / "blur.png"
            for path, img in ((a, sharp), (b, blur)):
                if Image is not None:
                    Image.fromarray(img).save(path)
                else:
                    cv2.imwrite(str(path), img)
            ma = bench.compute_video_metrics(a)
            mb = bench.compute_video_metrics(b, base=a)
        self.assertGreater(ma["lap_sharpness"], mb["lap_sharpness"])
        self.assertGreater(ma["acut_half"], mb["acut_half"])
        self.assertTrue(math.isfinite(mb["psnr_vs_base"]))
        self.assertIsNone(ma["psnr_vs_base"])

    def test_metrics_without_cv2(self):
        import sys
        from unittest import mock

        with mock.patch.dict(sys.modules, {"cv2": None}):
            self.assertIsNone(bench._optional_cv2())
            self.test_metrics_on_synthetic_image()
            self.assertEqual(bench._gray_frames(Path("clip.mp4"), 4), [])

    def test_psnr_identical(self):
        x = np.zeros((8, 8), np.uint8)
        self.assertEqual(bench.psnr(x, x), 99.0)


if __name__ == "__main__":
    unittest.main()
