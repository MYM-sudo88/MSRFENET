# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_compat_path = Path(__file__).resolve().parents[1] / "export.py"
_compat_spec = spec_from_file_location("_ultralytics_utils_export_compat", _compat_path)
if _compat_spec is None or _compat_spec.loader is None:
    raise ImportError(f"Unable to load export compatibility module: {_compat_path}")

_compat_module = module_from_spec(_compat_spec)
_compat_spec.loader.exec_module(_compat_module)

export_onnx = _compat_module.export_onnx
export_engine = _compat_module.export_engine

__all__ = ["export_onnx", "export_engine"]
