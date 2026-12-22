"""Retry behavior for Supabase workspace downloads.

storage3 wraps HTTP status errors as StorageException but lets
transport-level failures (connection reset mid-body, read timeouts)
escape raw — which used to surface as an unhandled 500 on
/preview/auto ("Connection reset by peer"). Downloads must retry
transient failures and report permanent ones as WorkspaceStorageError.
"""

import asyncio
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from storage3.exceptions import StorageApiError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.storage import (  # noqa: E402
    DOWNLOAD_ATTEMPTS,
    WorkspaceStorage,
    WorkspaceStorageError,
)


def _error_with_cause(message: str, cause: BaseException) -> WorkspaceStorageError:
    error = WorkspaceStorageError(message)
    error.__cause__ = cause
    return error


class TransientErrorClassificationTests(unittest.TestCase):
    def test_transport_errors_are_transient(self):
        error = _error_with_cause(
            "Supabase download failed", httpx.ReadError("Connection reset by peer")
        )
        self.assertTrue(WorkspaceStorage._is_transient_download_error(error))

    def test_builtin_connection_errors_are_transient(self):
        error = _error_with_cause(
            "Supabase download failed", ConnectionResetError("reset by peer")
        )
        self.assertTrue(WorkspaceStorage._is_transient_download_error(error))

    def test_timeout_errors_are_transient(self):
        error = _error_with_cause("Supabase download failed", TimeoutError("timed out"))
        self.assertTrue(WorkspaceStorage._is_transient_download_error(error))

    def test_server_errors_are_transient(self):
        error = _error_with_cause(
            "Supabase download failed",
            StorageApiError(message="boom", code="500", status=500),
        )
        self.assertTrue(WorkspaceStorage._is_transient_download_error(error))

    def test_rate_limiting_is_transient(self):
        error = _error_with_cause(
            "Supabase download failed",
            StorageApiError(message="slow down", code="429", status=429),
        )
        self.assertTrue(WorkspaceStorage._is_transient_download_error(error))

    def test_not_found_is_permanent(self):
        error = _error_with_cause(
            "Supabase download failed",
            StorageApiError(message="not found", code="404", status=404),
        )
        self.assertFalse(WorkspaceStorage._is_transient_download_error(error))

    def test_message_fallback_matches_connection_reset(self):
        error = WorkspaceStorageError("Connection reset by peer")
        self.assertTrue(WorkspaceStorage._is_transient_download_error(error))

    def test_unrelated_errors_are_permanent(self):
        error = WorkspaceStorageError("bucket must be private")
        self.assertFalse(WorkspaceStorage._is_transient_download_error(error))


class DownloadRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_failure_is_retried(self):
        storage = WorkspaceStorage(None)
        attempts = []

        def flaky_download(_key):
            attempts.append(1)
            if len(attempts) == 1:
                raise _error_with_cause(
                    "Supabase download failed for 'k': Connection reset by peer",
                    ConnectionResetError("Connection reset by peer"),
                )
            return b"payload"

        with (
            patch.object(storage, "_download", side_effect=flaky_download),
            patch("agents.storage.DOWNLOAD_RETRY_BASE_DELAY", 0),
        ):
            content = await asyncio.wait_for(
                storage._download_with_retry("k"), timeout=5
            )

        self.assertEqual(content, b"payload")
        self.assertEqual(len(attempts), 2)

    async def test_permanent_failure_is_not_retried(self):
        storage = WorkspaceStorage(None)
        attempts = []

        def missing_download(_key):
            attempts.append(1)
            raise _error_with_cause(
                "Supabase download failed",
                StorageApiError(message="not found", code="404", status=404),
            )

        with (
            patch.object(storage, "_download", side_effect=missing_download),
            patch("agents.storage.DOWNLOAD_RETRY_BASE_DELAY", 0),
        ):
            with self.assertRaises(WorkspaceStorageError):
                await asyncio.wait_for(
                    storage._download_with_retry("k"), timeout=5
                )

        self.assertEqual(len(attempts), 1)

    async def test_exhausted_retries_reraise_the_last_error(self):
        storage = WorkspaceStorage(None)
        attempts = []

        def always_reset(_key):
            attempts.append(1)
            raise _error_with_cause(
                "Supabase download failed: Connection reset by peer",
                ConnectionResetError("Connection reset by peer"),
            )

        with (
            patch.object(storage, "_download", side_effect=always_reset),
            patch("agents.storage.DOWNLOAD_RETRY_BASE_DELAY", 0),
        ):
            with self.assertRaises(WorkspaceStorageError) as ctx:
                await asyncio.wait_for(
                    storage._download_with_retry("k"), timeout=10
                )

        self.assertEqual(len(attempts), DOWNLOAD_ATTEMPTS)
        self.assertIn("Connection reset by peer", str(ctx.exception))

    async def test_raw_transport_error_is_wrapped_by_download(self):
        """_download must wrap raw httpx transport errors (storage3 lets
        them escape unwrapped) so callers always see WorkspaceStorageError."""

        class BrokenBucket:
            def download(self, _key):
                raise httpx.ReadError("Connection reset by peer")

        storage = WorkspaceStorage(None)
        storage.db = SimpleNamespace(
            storage=SimpleNamespace(from_=lambda _name: BrokenBucket())
        )
        with patch.object(storage, "_ensure_bucket", return_value="bucket"):
            with self.assertRaises(WorkspaceStorageError) as ctx:
                await asyncio.to_thread(storage._download, "agents/a/objects/x")

        self.assertIn("Connection reset by peer", str(ctx.exception))
        self.assertIsInstance(ctx.exception.__cause__, httpx.ReadError)


if __name__ == "__main__":
    unittest.main()
