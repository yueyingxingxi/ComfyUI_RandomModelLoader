import os
import random
import folder_paths
import comfy.sd

class RandomCheckpointLoader:
    @classmethod
    def INPUT_TYPES(cls):
        # 获取checkpoints文件夹路径（返回的是列表）
        checkpoints_dirs = folder_paths.get_folder_paths("checkpoints")
        
        # 🔧 修复：使用 os.walk() 递归扫描所有子文件夹
        model_files = []
        for checkpoints_dir in checkpoints_dirs:
            if os.path.exists(checkpoints_dir):
                # os.walk 会递归遍历所有子目录
                for root, dirs, files in os.walk(checkpoints_dir):
                    for filename in files:
                        if filename.endswith(('.safetensors', '.ckpt')):
                            model_files.append(filename)
        
        model_files = list(set(model_files))  # 去重
        model_files.sort()  # 排序
        
        return {
            "required": {
                "model_name": (model_files, {}),
                "use_random": ("BOOLEAN", {
                    "default": True, 
                    "label_on": "随机选择", 
                    "label_off": "手动选择"
                }),
                "seed": ("INT", {
                    "default": 0, 
                    "min": 0, 
                    "max": 0xffffffffffffffff
                }),
            },
        }
    
    RETURN_TYPES = ("MODEL", "CLIP", "VAE", "STRING")
    RETURN_NAMES = ("model", "clip", "vae", "selected_model_name")
    FUNCTION = "load_checkpoint"
    CATEGORY = "loaders"
    
    def load_checkpoint(self, model_name, use_random, seed):
        # 获取所有checkpoints文件夹路径
        checkpoints_dirs = folder_paths.get_folder_paths("checkpoints")
        
        # 🔧 修复：使用 os.walk() 递归扫描，并记录完整相对路径
        all_model_files = []
        for checkpoints_dir in checkpoints_dirs:
            if os.path.exists(checkpoints_dir):
                for root, dirs, files in os.walk(checkpoints_dir):
                    for filename in files:
                        if filename.endswith(('.safetensors', '.ckpt')):
                            # 保存 (根目录路径, 文件名) 元组
                            all_model_files.append((root, filename))
        
        if not all_model_files:
            raise Exception("在checkpoints文件夹中没有找到任何模型文件(.safetensors, .ckpt)")
        
        # 选择模型
        if use_random:
            if seed != 0:
                random.seed(seed)
            selected_dir, selected_model = random.choice(all_model_files)
        else:
            # 查找用户选择的模型文件在哪个目录
            selected_dir = None
            selected_model = model_name
            for root, filename in all_model_files:
                if filename == model_name:
                    selected_dir = root
                    break
            
            if selected_dir is None:
                raise Exception(f"找不到模型文件: {model_name}")
        
        # 构建完整路径并加载模型
        model_path = os.path.join(selected_dir, selected_model)
        
        if not os.path.exists(model_path):
            raise Exception(f"模型文件不存在: {model_path}")
        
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
            raise Exception(f"加载模型失败: {str(e)}")
        
        print(f"🎲 已加载模型: {selected_model}")
        return (model, clip, vae, selected_model)

NODE_CLASS_MAPPINGS = {
    "RandomCheckpointLoader": RandomCheckpointLoader
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RandomCheckpointLoader": "随机大模型加载器"
}
