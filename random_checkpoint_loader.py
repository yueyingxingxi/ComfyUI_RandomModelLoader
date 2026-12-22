    # 获取checkpoints文件夹路径（返回的是列表）
        checkpoints_dirs = folder_paths.get_folder_paths("checkpoints")

        # 获取所有模型文件并排序（从所有路径中收集）
        # 🔧 修复：使用 os.walk() 递归扫描所有子文件夹
        model_files = []
        for checkpoints_dir in checkpoints_dirs:
            if os.path.exists(checkpoints_dir):
                for filename in os.listdir(checkpoints_dir):
                    if filename.endswith(('.safetensors', '.ckpt')):
                        model_files.append(filename)
                # os.walk 会递归遍历所有子目录
                for root, dirs, files in os.walk(checkpoints_dir):
                    for filename in files:
                        if filename.endswith(('.safetensors', '.ckpt')):
                            model_files.append(filename)

        model_files = list(set(model_files))  # 去重
        model_files.sort()  # 排序
@@ -35,23 +37,25 @@ def INPUT_TYPES(cls):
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

        # 收集所有模型文件
        # 🔧 修复：使用 os.walk() 递归扫描，并记录完整相对路径
        all_model_files = []
        for checkpoints_dir in checkpoints_dirs:
            if os.path.exists(checkpoints_dir):
                for filename in os.listdir(checkpoints_dir):
                    if filename.endswith(('.safetensors', '.ckpt')):
                        all_model_files.append((checkpoints_dir, filename))
                for root, dirs, files in os.walk(checkpoints_dir):
                    for filename in files:
                        if filename.endswith(('.safetensors', '.ckpt')):
                            # 保存 (根目录路径, 文件名) 元组
                            all_model_files.append((root, filename))

        if not all_model_files:
            raise Exception("在checkpoints文件夹中没有找到任何模型文件(.safetensors, .ckpt)")
@@ -65,44 +69,35 @@ def load_checkpoint(self, model_name, use_random, seed):
            # 查找用户选择的模型文件在哪个目录
            selected_dir = None
            selected_model = model_name
            for checkpoints_dir, filename in all_model_files:
            for root, filename in all_model_files:
                if filename == model_name:
                    selected_dir = checkpoints_dir
                    selected_dir = root
                    break

            if selected_dir is None:
                raise Exception(f"找不到模型文件: {model_name}")

        
        # 构建完整路径并加载模型
        model_path = os.path.join(selected_dir, selected_model)

        if not os.path.exists(model_path):
            raise Exception(f"模型文件不存在: {model_path}")

        try:
            # 修复：安全处理返回值，兼容不同版本的ComfyUI
            result = comfy.sd.load_checkpoint_guess_config(
                model_path, 
                output_vae=True, 
                output_clip=True, 
                embedding_directory=folder_paths.get_folder_paths("embeddings")
            )

            # 调试信息：打印返回值信息
            print(f"🔍 调试信息: load_checkpoint_guess_config 返回了 {len(result)} 个值")
            
            # 安全解包：处理不同版本的返回值
            if len(result) == 3:
                model, clip, vae = result
                print("✅ 使用标准3返回值格式")
            elif len(result) == 4:
                # 新版本可能返回4个值，忽略第四个
                model, clip, vae, _ = result
                print("⚠️ 检测到新版本API格式(4返回值)，已适配")
            else:
                # 使用前三个值，忽略多余的
                model, clip, vae = result, result, result
                print(f"⚠️ 检测到非常规返回值({len(result)}个)，使用前三个值")
                model, clip, vae = result[0], result[1], result[2]

        except Exception as e:
            raise Exception(f"加载模型失败: {str(e)}")
@@ -113,7 +108,6 @@ def load_checkpoint(self, model_name, use_random, seed):
NODE_CLASS_MAPPINGS = {
    "RandomCheckpointLoader": RandomCheckpointLoader
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RandomCheckpointLoader": "随机大模型加载器"
}
