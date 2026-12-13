# SPDX-License-Identifier: Apache-2.0
"""Compatibility import for the package-owned PTQ codec."""

from ternarypeft.ptq_codec import transcode, unpack

__all__ = ["transcode", "unpack"]
