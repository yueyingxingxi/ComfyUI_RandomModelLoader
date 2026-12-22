import os
import random
import folder_paths
import comfy.sd
import json

class RandomCheckpointLoader:
    @classmethod
    def INPUT_TYPES(cls):
        # 构建层级结构
        hierarchy = cls._build_hierarchy()
        
        # 生成层级选项列表（带图标和缩进）
        hierarchy_options = cls._flatten_hierarchy_for_display(hierarchy, include_root=True)
        
        # 生成所有模型文件的完整路径列表（用于选择）
        all_model_files = cls._get_all_model_files(hierarchy)
        
        return {
            "required": {
                # 层级展开选择器（显示目录结构）
                "hierarchy_selector": (
                    hierarchy_options, 
                    {"default": 0}
                ),
                
                # 模型选择器（当选择目录时显示该目录下的模型）
                "model_name": (
                    ["请选择上级目录"] + all_model_files, 
                    {"default": "请选择上级目录"}
                ),
                
                # 随机选择开关
                "use_random": ("BOOLEAN", {
                    "default": True, 
                    "label_on": "随机选择", 
                    "label_off": "手动选择"
                }),
                
                # 随机种子
                "seed": ("INT", {
                    "default": 0, 
                    "min": 0, 
                    "max": 0xffffffffffffffff
                }),
            },
        }
    
    # ==================== 核心方法 ====================
    
    @classmethod
    def _build_hierarchy(cls):
        """
        构建模型文件夹的层级结构
        返回：{folder_name: {subfolder_name: {...}} 或 None(表示是模型文件)}
        """
        checkpoints_dirs = folder_paths.get_folder_paths("checkpoints")
        hierarchy = {}
        
        for checkpoints_dir in checkpoints_dirs:
            if not os.path.exists(checkpoints_dir):
                continue
            
            for root, dirs, files in os.walk(checkpoints_dir):
                # 获取相对路径（相对于 checkpoints 根目录）
                rel_path = os.path.relpath(root, checkpoints_dir)
                if rel_path == '.':
                    rel_path = ''
                
                # 计算层级深度
                if rel_path:
                    depth = len(rel_path.split(os.sep))
                else:
                    depth = 0
                
                # 更新目录列表（保持排序）
                dirs.sort()
                
                # 获取当前目录的父节点
                if rel_path:
                    parent_parts = rel_path.split(os.sep)
                    current_path = ''
                    for part in parent_parts[:-1]:
                        current_path = os.path.join(current_path, part) if current_path else part
                    
                    # 在父节点中添加当前目录
                    parent_node = cls._get_or_create_node(hierarchy, current_path)
                    current_folder_name = parent_parts[-1]
                    if current_folder_name not in parent_node:
                        parent_node[current_folder_name] = {}
                else:
                    # 根目录
                    current_folder_name = "📁 根目录"
                    if current_folder_name not in hierarchy:
                        hierarchy[current_folder_name] = {}
                
                # 添加模型文件到当前目录
                for filename in files:
                    if filename.endswith(('.safetensors', '.ckpt')):
                        rel_path = os.path.relpath(root, checkpoints_dir)
                        if rel_path == '.':
                            rel_path = ''
                        
                        # 计算模型在 hierarchy 中的完整路径
                        full_model_path = os.path.join(rel_path, filename) if rel_path else filename
                        
                        # 将模型添加到对应目录
                        node = cls._get_or_create_node(hierarchy, rel_path)
                        node[filename] = None  # None 表示是模型文件，不是目录
        
        return hierarchy
    
    @classmethod
    def _get_or_create_node(cls, hierarchy, path):
        """获取或创建节点"""
        if not path:
            return hierarchy.get("📁 根目录", {})
        
        parts = path.split(os.sep)
        node = hierarchy.get("📁 根目录", {})
        
        for part in parts:
            if part not in node:
                node[part] = {}
            node = node[part]
        
        return node
    
    @classmethod
    def _flatten_hierarchy_for_display(cls, hierarchy, depth=0, prefix="", include_root=True):
        """
        将层级结构扁平化为显示选项列表
        返回：["📁 根目录", "  📂 SD1.5", "    📄 model1.safetensors", ...]
        """
        options = []
        indent = "    " * depth
        
        # 根目录特殊处理
        if include_root and depth == 0:
            options.append(f"📁 根目录")
        
        # 遍历根目录下的内容
        root_node = hierarchy.get("📁 根目录", {})
        for key, value in sorted(root_node.items()):
            if value is None:
                # 是模型文件
                options.append(f"{indent}📄 {key}")
            else:
                # 是子目录
                options.append(f"{indent}📂 {key}")
                # 递归添加子目录内容
                options.extend(cls._flatten_hierarchy_for_display({key: value}, depth + 1, prefix + key, include_root=False))
        
        return options
    
    @classmethod
    def _get_all_model_files(cls, hierarchy):
        """获取所有模型文件的完整相对路径列表"""
        model_files = []
        cls._collect_models(hierarchy.get("📁 根目录", {}), "", model_files)
        return sorted(model_files)
    
    @classmethod
    def _collect_models(cls, node, current_path, result):
        """递归收集模型文件"""
        for key, value in node.items():
            if value is None:
                # 是模型文件
                full_path = os.path.join(current_path, key) if current_path else key
                result.append(full_path)
            else:
                # 是子目录
                new_path = os.path.join(current_path, key) if current_path else key
                cls._collect_models(value, new_path, result)
    
    # ==================== 节点配置 ====================
    
    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "STRING")
    RETURN_NAMES = ("model", "clip", "vae", "selected_model_name")
    FUNCTION = "load_checkpoint"
    CATEGORY = "loaders"
    
    # ==================== 加载逻辑 ====================
    
    def load_checkpoint(self, hierarchy_selector, model_name, use_random, seed):
        # 获取所有checkpoints文件夹路径
        checkpoints_dirs = folder_paths.get_folder_paths("checkpoints")
        
        # 构建层级结构
        hierarchy = self._build_hierarchy()
        
        # 获取所有模型文件的完整信息（目录 + 文件名）
        all_model_files = []
        for checkpoints_dir in checkpoints_dirs:
            if os.path.exists(checkpoints_dir):
                for root, dirs, files in os.walk(checkpoints_dir):
                    for filename in files:
                        if filename.endswith(('.safetensors', '.ckpt')):
                            all_model_files.append((root, filename))
        
        if not all_model_files:
            raise Exception("在 checkpoints 文件夹中没有找到任何模型文件 (.safetensors, .ckpt)")
        
        # 选择模型
        if use_random:
            if seed != 0:
                random.seed(seed)
            selected_dir, selected_model = random.choice(all_model_files)
        else:
            # 查找用户选择的模型文件
            selected_dir = None
            selected_model = model_name
            for root, filename in all_model_files:
                if filename == model_name:
                    selected_dir = root
                    break
            
            if selected_dir is None:
                raise Exception(f"找不到模型文件：{model_name}")
        
        # 构建完整路径并加载模型
        model_path = os.path.join(selected_dir, selected_model)
        
        if not os.path.exists(model_path):
            raise Exception(f"模型文件不存在：{model_path}")
        
        try:
            result = comfy.sd.load_checkpoint_guess_config(
                model_path, 
                output_vae=True, 
                output_clip=True, 
                embedding_directory=folder_paths.get_folder_paths("embeddings")
            )
            
            # 安全解包：处理不同版本的返回值
            if len(result) == 3:
                model, clip, vae = result
            elif len(result) == 4:
                model, clip, vae, _ = result
            else:
                model, clip, vae = result[0], result[1], result[2]
                
        except Exception as e:
            raise Exception(f"加载模型失败：{str(e)}")
        
        print(f"🎲 已加载模型：{selected_model}")
        return (model, clip, vae, selected_model)

# ==================== 注册节点 ====================

NODE_CLASS_MAPPINGS = {
    "RandomCheckpointLoader": RandomCheckpointLoader
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RandomCheckpointLoader": "📁 层级展开大模型加载器"
}
