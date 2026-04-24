#  从当前文件夹中导入所有节点类
from .random_checkpoint_loader import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# 将节点类注册到ComfyUI中
__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
