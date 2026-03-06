"""Given an image input, use CHURRO to perform the OCR-isation.
Return the raw XML output."""

from pathlib import Path
from typing import Union

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from transformers.image_utils import load_image


class TranscriptionExtractor:
    """Extract text transcriptions from images using the Churro model."""

    MODEL_NAME = "stanford-oval/churro-3B"
    SYSTEM_PROMPT = (
        "Transcribe the entirety of this historical document to XML format."
    )

    def __init__(self, max_new_tokens: int = 5000) -> None:
        """Initialize the transcription extractor.

        Args:
            max_new_tokens (int): Maximum number of tokens to generate.
        """
        self.max_new_tokens = max_new_tokens
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.dtype = (
            torch.bfloat16 if self.device.type == "cuda" else torch.float32
        )

        self.processor = AutoProcessor.from_pretrained(
            self.MODEL_NAME,
            min_pixels=512 * 28 * 28,
            max_pixels=5120 * 28 * 28,
            trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.MODEL_NAME,
            torch_dtype=self.dtype,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to(self.device).eval()

    def transcribe(self, file_path: Union[str, Path]) -> str:
        """Transcribe an image file to XML.

        Args:
            file_path (str | Path): Path to the image file.

        Returns:
            str: The raw XML transcription.
        """
        image = load_image(str(file_path)).convert("RGB")

        conversation = [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "image", "image": image}],
            },
        ]

        prompt = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt], images=[image], return_tensors="pt"
        )
        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }

        with torch.inference_mode():
            output = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )

        result = self.processor.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        return result

    def dump(
        self,
        input_folder: Union[str, Path],
        output_folder: Union[str, Path],
        extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    ) -> None:
        """Transcribe all images in a folder and save as text files.

        Args:
            input_folder (str | Path): Folder containing images to transcribe.
            output_folder (str | Path): Folder where to save transcriptions.
            extensions (tuple[str, ...]): Image file extensions to process.
        """
        input_folder = Path(input_folder)
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        image_files = [
            f for f in input_folder.iterdir()
            if f.suffix.lower() in extensions
        ]

        for image_file in image_files:
            transcription = self.transcribe(image_file)
            output_path = output_folder / f"{image_file.stem}.txt"
            output_path.write_text(transcription, encoding="utf-8")
