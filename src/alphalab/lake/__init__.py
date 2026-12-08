"""Hetzner S3 data lake client."""

__all__ = ["KeyInfo", "LakeClient", "LakeWriteError"]


def __getattr__(name: str):
    """The client (and boto3) loads on first use, so ``alphalab.lake.sidecar`` alone does not import boto3."""
    if name in __all__:
        from alphalab.lake import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
