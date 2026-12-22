import os
import random
import folder_paths
import comfy.sd
from typing import List, Dict, Any

class HierarchicalCheckpointLoader:
    """支持层级展开的大模型加载器"""
    
    # 缓存层级结构，避免重复计算
    _hierarchy_cache = {}
    _model_files_cache = []
    
    @classmethod
    def _get_checkpoints_dirs(cls):
        """获取所有 checkpoints 目录"""
        dirs = folder_paths.get_folder_paths("checkpoints")
        return [d for d in dirs if os.path.exists(d)]
    
    @classmethod
    def _build_hierarchy(cls) -> Dict[str, Any]:
        """
        构建层级结构
        返回格式：
        {
            "name": "根目录",
            "type": "folder",
            "children": [
                {"name": "子文件夹", "type": "folder", "children": [...]},
                {"name": "model.safetensors", "type": "model", "path": "子文件夹/model.safetensors"}
            ]
        }
        """
        checkpoints_dirs = cls._get_checkpoints_dirs()
        
        root = {"name": "📁 根目录", "type": "folder", "children": [], "depth": 0}
        all_models = []
        
        for checkpoints_dir in checkpoints_dirs:
            for root_path, dirs, files in os.walk(checkpoints_dir):
                rel_path = os.path.relpath(root_path, checkpoints_dir)
                if rel_path == '.':
                    rel_path = ''
                
                # 排序目录
                dirs.sort()
                
                # 找到或创建对应层级的节点
                current_node = root
                if rel_path:
                    parts = rel_path.split(os.sep)
                    for i, part in enumerate(parts):
                        found = False
                        for child in current_node["children"]:
                            if child["name"] == f"📂 {part}":
                                current_node = child
                                found = True
                                break
                        if not found:
                            new_node = {
                                "name": f"📂 {part}",
                                "type": "folder",
                                "children": [],
                                "depth": i + 1,
                                "path_prefix": os.path.join(rel_path, part) if i == len(parts) - 1 else part
                            }
                            current_node["children"].append(new_node)
                            current_node = new_node
                
                # 添加模型文件
                for filename in sorted(files):
                    if filename.endswith(('.safetensors', '.ckpt')):
                        full_rel_path = os.path.join(rel_path, filename) if rel_path else filename
                        model_info = {
                            "name": f"📄 {filename}",
                            "type": "model",
                            "path": full_rel_path,
                            "full_path": os.path.join(root_path, filename),
                            "depth": len(rel_path.split(os.sep)) + 1 if rel_path else 1
                        }
                        current_node["children"].append(model_info)
                        all_models.append(model_info)
        
        # 排序所有子节点（文件夹在前，模型在后）
        cls._sort_children(root)
        
        return root, all_models
    
    @classmethod
    def _sort_children(cls, node):
        """递归排序子节点"""
        if "children" in node:
            # 文件夹在前，模型在后
            folders = [c for c in node["children"] if c["type"] == "folder"]
            models = [c for c in node["children"] if c["type"] == "model"]
            node["children"] = sorted(folders, key=lambda x: x["name"]) + sorted(models, key=lambda x: x["name"])
            
            for child in node["children"]:
                cls._sort_children(child)
    
    @classmethod
    def _flatten_to_options(cls, node, options=None, expanded=None):
        """
        扁平化为下拉选项
        expanded: 已展开的目录列表（用于显示展开内容）
        """
        if options is None:
            options = []
        if expanded is None:
            expanded = set()
        
        # 添加当前节点
        indent = "   " * node.get("depth", 0)
        display_name = f"{indent}{node['name']}"
        options.append(display_name)
        
        # 如果是文件夹且已展开，添加子节点
        if node["type"] == "folder" and node["name"] in expanded:
            for child in node.get("children", []):
                cls._flatten_to_options(child, options, expanded)
        
        return options
    
    @classmethod
    def INPUT_TYPES(cls):
        """定义输入类型"""
        # 构建层级结构
        hierarchy, all_models = cls._build_hierarchy()
        
        # 默认显示一级菜单（只有根目录和直接子项）
        default_options = []
        default_options.append("📁 根目录")
        for child in hierarchy.get("children", []):
            default_options.append(f"   📂 {child['name'].replace('📂 ', '')}")
            default_options.append(f"      📄 {child['name'].replace('📄 ', '')}")
        
        # 所有模型文件列表
        all_model_names = [m["name"].replace("📄 ", "") for m in all_models]
        
        return {
            "required": {
                # 层级展开选择器
                "hierarchy_selector": (
                    default_options,
                    {"default": "📁 根目录"}
                ),
                
                # 模型选择器
                "model_name": (
                    ["⬆️ 请选择上级目录"] + all_model_names,
                    {"default": "⬆️ 请选择上级目录"}
                ),
                
                # 随机选择
                "use_random": ("BOOLEAN", {
                    "default": True, 
                    "label_on": "🎲 随机选择", 
                    "label_off": "👆 手动选择"
                }),
                
                # 种子
                "seed": ("INT", {
                    "default": 0, 
                    "min": 0, 
                    "max": 0xffffffffffffffff
                }),
            },
            "optional": {
                # 可选：展开层级（可通过其他节点控制）
                "expand_level": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 10,
                    "display": "number"
                }),
            }
        }
    
    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "STRING", "STRING")
    RETURN_NAMES = ("model", "clip", "vae", "selected_model_name", "hierarchy_info")
    FUNCTION = "load_checkpoint"
    CATEGORY = "📁 模型加载/层级加载器"
    
    def load_checkpoint(self, hierarchy_selector, model_name, use_random, seed, expand_level=1):
        # 获取所有模型文件
        checkpoints_dirs = self._get_checkpoints_dirs()
        all_model_files = []
        
        for checkpoints_dir in checkpoints_dirs:
            for root, dirs, files in os.walk(checkpoints_dir):
                for filename in files:
                    if filename.endswith(('.safetensors', '.ckpt')):
                        all_model_files.append((root, filename))
        
        if not all_model_files:
            raise Exception("❌ 在 checkpoints 文件夹中没有找到任何模型文件")
        
        # 选择模型
        if use_random:
            if seed != 0:
                random.seed(seed)
            selected_dir, selected_model = random.choice(all_model_files)
        else:
            selected_dir = None
            for root, filename in all_model_files:
                if filename == model_name:
                    selected_dir = root
                    break
            
            if selected_dir is None:
                raise Exception(f"❌ 找不到模型文件：{model_name}")
        
        # 构建完整路径
        model_path = os.path.join(selected_dir, selected_model)
        
        if not os.path.exists(model_path):
            raise Exception(f"❌ 模型文件不存在：{model_path}")
        
        # 加载模型
        try:
            result = comfy.sd.load_checkpoint_guess_config(
                model_path, 
                output_vae=True, 
                output_clip=True, 
                embedding_directory=folder_paths.get_folder_paths("embeddings")
            )
            
            if len(result) == 3:
                model, clip, vae = result
            elif len(result) == 4:
                model, clip, vae, _ = result
            else:
                model, clip, vae = result[0], result[1], result[2]
                
        except Exception as e:
            raise Exception(f"❌ 加载模型失败：{str(e)}")
        
        # 生成层级信息字符串（用于显示）
        hierarchy_info = self._generate_hierarchy_display(expand_level)
        
        print(f"✅ 已加载模型：{selected_model}")
        return (model, clip, vae, selected_model, hierarchy_info)
    
    def _generate_hierarchy_display(self, expand_level):
        """生成层级显示字符串"""
        hierarchy, _ = self._build_hierarchy()
        lines = []
        
        def traverse(node, level):
            indent = "│   " * level
            if level == 0:
                lines.append(f"{indent}📁 {node['name']}")
            elif node["type"] == "folder":
                lines.append(f"{indent}├── 📂 {node['name']}")
            else:
                lines.append(f"{indent}└── 📄 {node['name']}")
            
            if level < expand_level and node["type"] == "folder":
                for child in node.get("children", []):
                    traverse(child, level + 1)
        
        traverse(hierarchy, 0)
        return "\n".join(lines)

NODE_CLASS_MAPPINGS = {
    "HierarchicalCheckpointLoader": HierarchicalCheckpointLoader
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HierarchicalCheckpointLoader": "📁 层级展开大模型加载器"
}
