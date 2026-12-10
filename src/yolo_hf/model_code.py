"""从已授权的模型包中导入 PyTorch 子类。"""

from hashlib import sha256
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
import sys

from torch import nn


def load_model_class(directory: Path, reference: str, base_model: type[nn.Module]) -> type[nn.Module]:
    module_name, _, class_name = reference.partition(".")
    if not module_name.isidentifier() or not class_name.isidentifier():
        raise ValueError("auto_map.YoloHFModel must be a local reference such as modeling.CustomModel")

    directory = directory.resolve()
    if not (directory / f"{module_name}.py").is_file():
        raise FileNotFoundError(directory / f"{module_name}.py")

    # 每个快照独占包名，仓库代码可通过相对导入引用同一快照的文件。
    namespace = "_yolo_hf_bundle_" + sha256(bytes(directory)).hexdigest()
    spec = ModuleSpec(namespace, loader=None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    sys.modules.setdefault(namespace, module_from_spec(spec))
    module = import_module(f"{namespace}.{module_name}")
    model_class = getattr(module, class_name, None)
    if not isinstance(model_class, type) or model_class is base_model or not issubclass(model_class, base_model):
        raise ValueError(f"{reference} must define a subclass of {base_model.__name__}")
    return model_class
