"""Object storage adapter supporting local filesystem and S3 / MinIO buckets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from sar_copilot.core.config import Settings


class StorageAdapter(Protocol):
    """Unified artifact storage interface for COGs and GeoParquet tables."""

    def publish_file(self, local_path: Path, object_key: str) -> str:
        """Persist local file to configured storage and return canonical URI."""

    def object_exists(self, object_key: str) -> bool:
        """Check whether an artifact key exists."""


@dataclass
class LocalStorageAdapter:
    """Local filesystem storage backend."""

    root_dir: Path

    def publish_file(self, local_path: Path, object_key: str) -> str:
        target = (self.root_dir / object_key).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if local_path.resolve() != target:
            target.write_bytes(local_path.read_bytes())
        return str(target)

    def object_exists(self, object_key: str) -> bool:
        return (self.root_dir / object_key).exists()


@dataclass
class S3StorageAdapter:
    """S3 / MinIO artifact storage backend backed by boto3."""

    bucket: str
    endpoint_url: str | None = None
    region_name: str = "us-east-1"

    def _client(self):
        import boto3

        kwargs = {"region_name": self.region_name}
        if self.endpoint_url:
            kwargs["endpoint_url"] = self.endpoint_url
        return boto3.client("s3", **kwargs)

    def publish_file(self, local_path: Path, object_key: str) -> str:
        client = self._client()
        client.upload_file(str(local_path), self.bucket, object_key)
        return f"s3://{self.bucket}/{object_key}"

    def object_exists(self, object_key: str) -> bool:
        from botocore.exceptions import ClientError

        client = self._client()
        try:
            client.head_object(Bucket=self.bucket, Key=object_key)
            return True
        except ClientError:
            return False


def get_storage_adapter(settings: Settings) -> StorageAdapter:
    """Instantiate configured StorageAdapter (local or S3/MinIO)."""
    if settings.storage_backend == "s3" and settings.s3_bucket.strip():
        return S3StorageAdapter(
            bucket=settings.s3_bucket.strip(),
            endpoint_url=settings.s3_endpoint_url.strip() or None,
            region_name=settings.s3_region,
        )
    return LocalStorageAdapter(root_dir=settings.data_dir)
