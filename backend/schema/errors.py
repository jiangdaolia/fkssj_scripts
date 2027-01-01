"""配置契约层共享校验异常定义。"""

from __future__ import annotations


class ConfigValidationError(ValueError):
    """期望配置权威跨字段或类型边界校验失败。"""


__all__ = ["ConfigValidationError"]
