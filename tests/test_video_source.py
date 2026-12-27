"""Tests for app/video_source.py - video discovery and reading logic."""

from unittest.mock import patch


# ---------------------------------------------------------------------------
# get_available_videos
# ---------------------------------------------------------------------------


class TestGetAvailableVideos:
    """Tests for the get_available_videos() function."""

    def test_empty_directory(self, tmp_path):
        """Returns empty list when videos dir is empty."""
        from app.video_source import get_available_videos

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(tmp_path / "videos")
            result = get_available_videos()
            assert result == []

    def test_creates_directory_if_missing(self, tmp_path):
        """Creates the videos directory if it doesn't exist."""
        from app.video_source import get_available_videos

        videos_path = tmp_path / "nonexistent_videos"
        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_path)
            result = get_available_videos()
            assert result == []
            assert videos_path.exists()

    def test_ignores_non_video_files(self, tmp_path):
        """Only returns files with video extensions."""
        from app.video_source import get_available_videos

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()
        (videos_dir / "readme.txt").write_text("not a video")
        (videos_dir / "image.png").write_bytes(b"\x89PNG")
        (videos_dir / "data.json").write_text("{}")

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            # Even if cv2 can't open them, non-video extensions should be skipped
            result = get_available_videos()
            assert result == []

    def test_lists_video_files(self, tmp_path, create_dummy_video):
        """Returns metadata for valid video files."""
        from app.video_source import get_available_videos

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()
        create_dummy_video("clip.mp4", directory=videos_dir)

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            result = get_available_videos()
            assert len(result) == 1
            assert result[0]["name"] == "clip.mp4"
            assert "duration" in result[0]
            assert "fps" in result[0]


# ---------------------------------------------------------------------------
# get_video_path
# ---------------------------------------------------------------------------


class TestGetVideoPath:
    """Tests for the get_video_path() function."""

    def test_returns_path_for_existing_file(self, tmp_path, create_dummy_video):
        """Returns full path when video exists."""
        from app.video_source import get_video_path

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()
        create_dummy_video("test.mp4", directory=videos_dir)

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            path = get_video_path("test.mp4")
            assert path is not None
            assert path.endswith("test.mp4")

    def test_returns_none_for_missing_file(self, tmp_path):
        """Returns None when video doesn't exist."""
        from app.video_source import get_video_path

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            path = get_video_path("nonexistent.mp4")
            assert path is None

    def test_blocks_directory_traversal(self, tmp_path):
        """Rejects path traversal attempts."""
        from app.video_source import get_video_path

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            assert get_video_path("../../etc/passwd") is None
            assert get_video_path("../secret.mp4") is None

    def test_blocks_sibling_directory_prefix_escape(self, tmp_path):
        """A sibling directory with the same prefix is not inside videos_dir."""
        from app.video_source import get_video_path

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()
        sibling_dir = tmp_path / "videos_evil"
        sibling_dir.mkdir()
        escaped_video = sibling_dir / "secret.mp4"
        escaped_video.write_bytes(b"\x00" * 1024)

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            assert get_video_path(str(escaped_video)) is None

    def test_blocks_symlink_loop(self, tmp_path):
        """Invalid symlink loops are treated as missing videos, not server errors."""
        from app.video_source import get_video_path

        videos_dir = tmp_path / "videos"
        videos_dir.mkdir()
        (videos_dir / "loop_a.mp4").symlink_to("loop_b.mp4")
        (videos_dir / "loop_b.mp4").symlink_to("loop_a.mp4")

        with patch("app.video_source.config") as mock_config:
            mock_config.videos_dir = str(videos_dir)
            assert get_video_path("loop_a.mp4") is None
