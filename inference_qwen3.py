import torch
from transformers import Qwen3VLMoeForConditionalGeneration, AutoTokenizer, AutoProcessor, AutoConfig
from huggingface_hub import snapshot_download
from qwen_vl_utils import process_vision_info
from PIL import Image

class CustomModel:
    def __init__(self, model_path):
        # default: Load the model on the available device(s)

        # local_dir = snapshot_download(
        #     repo_id="comin/OmniVerifier-7B",
        #     local_dir="/share/yinyiwen/models/OmniVerifier-7B",
        #     local_dir_use_symlinks=False 
        # )

        # config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        # # Ensure text_config is a proper config object
        # if isinstance(config.text_config, dict):
        #     from transformers import PretrainedConfig
        #     config.text_config = PretrainedConfig.from_dict(config.text_config)
        # # Same for vision_config
        # if isinstance(config.vision_config, dict):
        #     config.vision_config = PretrainedConfig.from_dict(config.vision_config)


        self.model = Qwen3VLMoeForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )

        self.processor = AutoProcessor.from_pretrained(model_path, use_fast=False, trust_remote_code=True,)
    

    def infer_with_custom_prompt(self, system_content, image_path, validation_target):

        question = system_content + f"""

Validation Target: {validation_target}
"""

        # print("Model path:", self.model.config._name_or_path)
        # print("Tokenizer path:", self.processor.tokenizer.name_or_path)
        # print("Special tokens:", self.processor.tokenizer.special_tokens_map)
        # print(self.processor.tokenizer.__class__)

        messages = [
            # {"role": "system", "content": system_content},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": Image.open(image_path)},
                    {"type": "text", "text": question}
                ]
            }
        ]
        print(messages)

        # Preparation for inference
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        # print("Type of image_inputs[0]:", type(inputs.images[0]))

        # Inference: Generation of the output
        generated_ids = self.model.generate(**inputs, max_new_tokens=128)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=True, 
        )

        # print("Processor class:", type(self.processor))
        # print("Tokenizer vocab size:", len(self.processor.tokenizer))
        # print("Sample generated length:", len(generated_ids_trimmed[0]))
        # print("Sample generated ids:", generated_ids_trimmed[0][:50])
        # print("Decoded sample:", self.processor.decode(generated_ids_trimmed[0][:50]))


        return output_text
