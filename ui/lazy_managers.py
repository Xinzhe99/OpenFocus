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

    @property
    def render_manager(self):
        manager = self._lazy_manager("_render_manager_instance", "RenderManager")
        if not self.__dict__.get("_render_manager_wired"):
            self.__dict__["_render_manager_wired"] = True
            signals = getattr(manager, "signals", None)
            render_finished = getattr(signals, "render_finished", None)
            focus = getattr(self, "_focus_canvas_for_state", None)
            if render_finished is not None and focus is not None:
                render_finished.connect(lambda produced: focus(result=True) if produced else None)
        return manager

    @render_manager.setter
    def render_manager(self, value):
        self.__dict__["_render_manager_instance"] = value

    @property
    def render_queue(self):
        manager = self.__dict__.get("_render_queue_instance")
        if manager is None:
            from controllers.render_queue_store import RenderQueueStore
            from ui.render_queue_manager import RenderQueueManager
            from utils.app_paths import user_data_dir
            manager = self.__dict__["_render_queue_instance"] = RenderQueueManager(
                runner=lambda item: self.render_manager.start_queued_render(item),
                cancel_runner=lambda item: self.render_manager.cancel_queued_render(item),
                is_pipeline_busy=lambda: self.render_manager.is_pipeline_busy(),
                parent=self)
            manager.queue_changed.connect(self._refresh_render_queue_badge)
            manager.all_jobs_finished.connect(self._on_render_queue_all_finished)
            self._render_queue_store = RenderQueueStore(
                manager, user_data_dir() / "render-queue.json",
                persist=not getattr(self, "_is_secondary_instance", False))
        return manager

    @render_queue.setter
    def render_queue(self, value):
        self.__dict__["_render_queue_instance"] = value
