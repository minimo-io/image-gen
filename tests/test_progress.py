import unittest

import studio


class ProgressParsingTests(unittest.TestCase):
    def setUp(self):
        self.old_lines = studio.JOB["lines"]
        self.old_cur = studio.JOB["cur"]

    def tearDown(self):
        studio.JOB["lines"] = self.old_lines
        studio.JOB["cur"] = self.old_cur

    def progress_for(self, *lines):
        studio.JOB["lines"] = list(lines[:-1])
        studio.JOB["cur"] = lines[-1]
        return studio._progress()

    def test_sd_cpp_sampling_includes_eta(self):
        self.assertEqual(
            self.progress_for("| 17/18 - 34.92s/it - ETA 00:37"),
            {"label": "Sampling", "cur": 17, "total": 18, "eta": "00:37"},
        )

    def test_sd_cpp_sampling_without_eta(self):
        self.assertEqual(
            self.progress_for("| 17/18 - 34.92s/it"),
            {"label": "Sampling", "cur": 17, "total": 18, "eta": None},
        )

    def test_tqdm_sampling_uses_remaining_time(self):
        line = " 94%|█████████▍| 17/18 [00:12<00:02, 1.44it/s]"
        self.assertEqual(
            self.progress_for(line),
            {"label": "Sampling", "cur": 17, "total": 18, "eta": "00:02"},
        )

    def test_download_progress_has_no_eta(self):
        self.assertEqual(
            self.progress_for("Downloading model.safetensors:  42%|####      | 42/100"),
            {"label": "Downloading", "cur": 42, "total": 100, "eta": None},
        )

    def test_latest_matching_line_wins(self):
        self.assertEqual(
            self.progress_for(
                "| 3/18 - 34.92s/it - ETA 09:00",
                "| 17/18 - 34.92s/it - ETA 00:37",
            ),
            {"label": "Sampling", "cur": 17, "total": 18, "eta": "00:37"},
        )

    def test_no_match_returns_none(self):
        self.assertIsNone(self.progress_for("loading tensors completed"))


if __name__ == "__main__":
    unittest.main()
