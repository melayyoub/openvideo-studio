from __future__ import annotations

import unittest

from wan2_installer import parse_comfyui_tags


class ComfyUISourceTests(unittest.TestCase):
    def test_selects_newest_stable_tag_from_git_version_sorted_output(self):
        output = "\n".join(
            [
                "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def\trefs/tags/v0.49.3",
                "e75193d3fb7218b5bc53d8be6f2542a6cbcc5def\trefs/tags/v0.49.2",
                "c75193d3fb7218b5bc53d8be6f2542a6cbcc5def\trefs/tags/v0.49.2^{}",
                "d000000000000000000000000000000000000000\trefs/tags/v0.50.0-rc1",
                "81ede5430d11d1b4020e8bf0d84fbf990896696e\trefs/tags/v0.49.0",
            ]
        )

        self.assertEqual(
            parse_comfyui_tags(output),
            ("v0.49.3", "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def"),
        )

    def test_uses_peeled_commit_for_annotated_tag(self):
        output = "\n".join(
            [
                "e75193d3fb7218b5bc53d8be6f2542a6cbcc5def\trefs/tags/v0.49.3",
                "c75193d3fb7218b5bc53d8be6f2542a6cbcc5def\trefs/tags/v0.49.3^{}",
            ]
        )

        self.assertEqual(
            parse_comfyui_tags(output),
            ("v0.49.3", "c75193d3fb7218b5bc53d8be6f2542a6cbcc5def"),
        )

    def test_rejects_output_without_a_stable_semver_tag(self):
        with self.assertRaisesRegex(RuntimeError, "No stable ComfyUI"):
            parse_comfyui_tags(
                "a75193d3fb7218b5bc53d8be6f2542a6cbcc5def\trefs/tags/v0.50.0-rc1"
            )


if __name__ == "__main__":
    unittest.main()
