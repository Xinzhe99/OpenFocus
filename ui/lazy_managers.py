"""Lazy per-window manager properties resolved on first use."""
from __future__ import annotations

import sys


class LazyManagersMixin:
    """Defer non-critical controller imports/construction until a feature uses them."""

    def _lazy_manager(self, attr: str, name: str):
        instance = self.__dict__.get(attr)
        if instance is None:
            module = sys.modules.get("main") or sys.modules.get("__main__")
            resolve = getattr(module, "_resolve_lazy", None)
            if resolve is None:
                from controllers import ExportManager, LabelManager, OutputManager, TransformManager
                resolve = lambda key: {
                    "OutputManager": OutputManager, "LabelManager": LabelManager,
                    "ExportManager": ExportManager, "TransformManager": TransformManager,
                }[key]
            instance = resolve(name)(self)
            self.__dict__[attr] = instance
        return instance

    @property
    def output_manager(self):
        return self._lazy_manager("_output_manager_instance", "OutputManager")

    @output_manager.setter
    def output_manager(self, value):
        self.__dict__["_output_manager_instance"] = value

    @property
    def label_manager(self):
        return self._lazy_manager("_label_manager_instance", "LabelManager")

    @label_manager.setter
    def label_manager(self, value):
        self.__dict__["_label_manager_instance"] = value

    @property
    def export_manager(self):
        return self._lazy_manager("_export_manager_instance", "ExportManager")

    @export_manager.setter
    def export_manager(self, value):
        self.__dict__["_export_manager_instance"] = value

    @property
    def transform_manager(self):
        return self._lazy_manager("_transform_manager_instance", "TransformManager")

    @transform_manager.setter
    def transform_manager(self, value):
        self.__dict__["_transform_manager_instance"] = value
