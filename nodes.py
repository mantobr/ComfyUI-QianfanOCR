"""
ComfyUI-QianfanOCR v0.2

Runs baidu/Qianfan-OCR inside ComfyUI, using ComfyUI's own queue and Python process.
No FastAPI, no vLLM required, no external backend, no extra port.

Install folder:
    ComfyUI/custom_nodes/ComfyUI-QianfanOCR/

Important:
- If imported workflow shows UNKNOWN widgets and a red X, ComfyUI did not load this custom node.
  Check ComfyUI console and the folder path.
- This module avoids importing transformers/model code at ComfyUI startup. The model is loaded only
  when the Load Model node executes.
"""
from __future__ import annotations

import gc
import glob
import io
import json
import os
import re
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence, Tuple

try:
    import folder_paths  # ComfyUI runtime helper
except Exception:  # pragma: no cover
    folder_paths = None

MODEL_CACHE: Dict[str, Dict[str, Any]] = {}
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_OCR_PROMPT = """Extraia todo o texto visível desta página/imagem.
Preserve a ordem de leitura.
Mantenha quebras de linha úteis.
Se houver tabelas, retorne em Markdown.
Se houver fórmulas, preserve em LaTeX quando possível.
Não invente texto ilegível; marque como [ilegível].
Retorne somente o conteúdo extraído."""

JSON_OCR_PROMPT = """Extraia o OCR desta página/imagem e retorne somente JSON válido neste formato:
{
  "text": "...",
  "markdown": "...",
  "warnings": []
}
Preserve a ordem de leitura.
Se houver tabelas, retorne em Markdown no campo markdown.
Se houver fórmulas, preserve em LaTeX quando possível.
Não invente texto ilegível; use "[ilegível]"."""

HTML_OCR_PROMPT = """Extraia o conteúdo desta página/imagem em HTML semântico simples.
Use parágrafos, listas e tabelas HTML quando fizer sentido.
Não invente texto ilegível; marque como [ilegível].
Retorne somente o HTML extraído."""

PLAIN_TEXT_OCR_PROMPT = """Extraia todo o texto visível desta página/imagem em texto puro.
Preserve a ordem de leitura e quebras de linha úteis.
Não invente texto ilegível; marque como [ilegível].
Retorne somente o texto extraído."""


def _import_numpy():
    import numpy as np  # type: ignore
    return np


def _import_pil():
    from PIL import Image, ImageOps, ImageSequence  # type: ignore
    return Image, ImageOps, ImageSequence


def _import_torch():
    import torch  # type: ignore
    return torch


def _import_fitz():
    import fitz  # type: ignore
    return fitz


@dataclass
class PageItem:
    source: str
    document_index: int
    page_index: int
    page_label: str
    image: Any
    kind: str


def _comfy_root() -> Path:
    return Path(os.getcwd()).resolve()


def _input_dir() -> Path:
    if folder_paths is not None:
        try:
            return Path(folder_paths.get_input_directory()).resolve()
        except Exception:
            pass
    return _comfy_root() / "input"


def _output_dir() -> Path:
    if folder_paths is not None:
        try:
            return Path(folder_paths.get_output_directory()).resolve()
        except Exception:
            pass
    return _comfy_root() / "output"


def _temp_dir() -> Path:
    if folder_paths is not None:
        try:
            return Path(folder_paths.get_temp_directory()).resolve()
        except Exception:
            pass
    return _comfy_root() / "temp"


def _resolve_path(path_text: str) -> Path:
    p = Path(str(path_text).strip().strip('"').strip("'"))
    if p.is_absolute():
        return p.resolve()

    candidates = [
        _comfy_root() / p,
        _input_dir() / p,
        _output_dir() / p,
        _temp_dir() / p,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (_comfy_root() / p).resolve()


def _parse_paths_string(paths_text: str) -> List[str]:
    if not paths_text:
        return []
    text = str(paths_text).strip()
    if not text:
        return []

    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x) for x in data]
        if isinstance(data, dict):
            if isinstance(data.get("files"), list):
                return [str(x) for x in data["files"]]
            if isinstance(data.get("paths"), list):
                return [str(x) for x in data["paths"]]
    except Exception:
        pass

    parts: List[str] = []
    for line in re.split(r"[\n;]+", text):
        line = line.strip().strip('"').strip("'")
        if line:
            parts.append(line)
    return parts


def _safe_slug(value: str, default: str = "document") -> str:
    stem = Path(value).stem if value else default
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._-")
    return stem or default


def _resize_pil(image: Any, max_side: int) -> Any:
    _Image, ImageOps, _ImageSequence = _import_pil()
    image = ImageOps.exif_transpose(image).convert("RGB")
    if not max_side or max_side <= 0:
        return image
    w, h = image.size
    biggest = max(w, h)
    if biggest <= max_side:
        return image
    scale = max_side / float(biggest)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return image.resize(new_size, _Image.Resampling.LANCZOS)


def _pil_to_tensor(images: Sequence[Any]) -> Any:
    torch = _import_torch()
    np = _import_numpy()
    Image, _ImageOps, _ImageSequence = _import_pil()

    if not images:
        arr = np.zeros((1, 64, 64, 3), dtype=np.float32)
        return torch.from_numpy(arr)

    rgb_images = [img.convert("RGB") for img in images]
    max_w = max(img.size[0] for img in rgb_images)
    max_h = max(img.size[1] for img in rgb_images)
    batch = []
    for img in rgb_images:
        canvas = Image.new("RGB", (max_w, max_h), (255, 255, 255))
        canvas.paste(img, (0, 0))
        arr = np.asarray(canvas).astype(np.float32) / 255.0
        batch.append(arr)
    return torch.from_numpy(np.stack(batch, axis=0))


def _tensor_to_pil_batch(image_tensor: Any, max_image_side: int = 0) -> List[Any]:
    if image_tensor is None:
        return []
    torch = _import_torch()
    np = _import_numpy()
    Image, _ImageOps, _ImageSequence = _import_pil()

    t = image_tensor
    try:
        if hasattr(t, "detach"):
            t = t.detach().cpu()
        arr = np.asarray(t)
    except Exception:
        return []

    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        return []

    out: List[Any] = []
    for item in arr:
        item = np.clip(item * 255.0, 0, 255).astype(np.uint8)
        if item.shape[-1] == 4:
            img = Image.fromarray(item, mode="RGBA").convert("RGB")
        else:
            img = Image.fromarray(item[..., :3], mode="RGB")
        out.append(_resize_pil(img, max_image_side))
    return out


def _load_image_file(path: Path, max_image_side: int) -> List[Any]:
    Image, _ImageOps, ImageSequence = _import_pil()
    with Image.open(path) as img:
        if path.suffix.lower() in {".tif", ".tiff"}:
            frames = []
            for frame in ImageSequence.Iterator(img):
                frames.append(_resize_pil(frame.copy(), max_image_side))
            return frames or [_resize_pil(img.copy(), max_image_side)]
        return [_resize_pil(img.copy(), max_image_side)]


def _load_pdf_pages(path: Path, dpi: int, max_image_side: int, max_pages: int) -> List[Any]:
    fitz = _import_fitz()
    Image, _ImageOps, _ImageSequence = _import_pil()
    pages: List[Any] = []
    doc = fitz.open(str(path))
    try:
        zoom = max(36, int(dpi)) / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        page_count = len(doc)
        limit = page_count if max_pages <= 0 else min(page_count, max_pages)
        for idx in range(limit):
            page = doc.load_page(idx)
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            pages.append(_resize_pil(img, max_image_side))
    finally:
        doc.close()
    return pages


def _iter_file_pages(paths: Sequence[str], pdf_dpi: int, max_image_side: int, max_pages_per_document: int) -> Generator[PageItem, None, None]:
    doc_index = 0
    for raw in paths:
        path = _resolve_path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {raw} -> {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Esperado arquivo, mas recebi pasta: {path}")
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        doc_index += 1
        if ext == ".pdf":
            images = _load_pdf_pages(path, pdf_dpi, max_image_side, max_pages_per_document)
            kind = "pdf"
        else:
            images = _load_image_file(path, max_image_side)
            if max_pages_per_document > 0:
                images = images[:max_pages_per_document]
            kind = "image" if len(images) == 1 else "multipage_image"

        for i, img in enumerate(images, start=1):
            yield PageItem(
                source=str(path),
                document_index=doc_index,
                page_index=i,
                page_label=f"{Path(path).name}#page={i}",
                image=img,
                kind=kind,
            )


def _choose_prompt(mode: str, custom_prompt: str) -> str:
    custom_prompt = (custom_prompt or "").strip()
    if custom_prompt:
        return custom_prompt
    mode = (mode or "markdown").strip().lower()
    if mode == "json":
        return JSON_OCR_PROMPT
    if mode == "html":
        return HTML_OCR_PROMPT
    if mode == "plain_text":
        return PLAIN_TEXT_OCR_PROMPT
    return DEFAULT_OCR_PROMPT


def _torch_dtype(dtype_name: str):
    torch = _import_torch()
    name = (dtype_name or "auto").lower()
    if name == "bfloat16":
        return torch.bfloat16
    if name in {"float16", "fp16", "half"}:
        return torch.float16
    if name in {"float32", "fp32"}:
        return torch.float32
    return "auto"


def _device_string(device: str) -> str:
    torch = _import_torch()
    device = (device or "auto").lower()
    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    return device


def _model_cache_key(model_id: str, device: str, dtype: str, quantization: str) -> str:
    return json.dumps({"model_id": model_id, "device": device, "dtype": dtype, "quantization": quantization}, sort_keys=True)


def _load_qianfan_model(model_id: str, device: str, dtype: str, quantization: str, trust_remote_code: bool) -> Dict[str, Any]:
    torch = _import_torch()
    key = _model_cache_key(model_id, device, dtype, quantization)
    if key in MODEL_CACHE:
        return MODEL_CACHE[key]

    from transformers import AutoModelForImageTextToText, AutoProcessor

    resolved_device = _device_string(device)
    torch_dtype = _torch_dtype(dtype)
    quant = (quantization or "none").lower()

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": bool(trust_remote_code),
        "low_cpu_mem_usage": True,
    }

    if torch_dtype != "auto":
        model_kwargs["torch_dtype"] = torch_dtype
    elif resolved_device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    if quant in {"8bit", "4bit"}:
        try:
            from transformers import BitsAndBytesConfig
            if quant == "8bit":
                model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            model_kwargs["device_map"] = "auto"
        except Exception as exc:
            raise RuntimeError(
                f"Quantização {quant} solicitada, mas bitsandbytes/transformers não está pronto: {exc}"
            )
    elif resolved_device == "cuda":
        model_kwargs["device_map"] = "auto"

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=bool(trust_remote_code))
    model = AutoModelForImageTextToText.from_pretrained(model_id, **model_kwargs)

    if quant == "none" and "device_map" not in model_kwargs:
        model = model.to(resolved_device)

    model.eval()
    payload = {
        "model": model,
        "processor": processor,
        "model_id": model_id,
        "device": resolved_device,
        "dtype": dtype,
        "quantization": quant,
        "loaded_at": datetime.now().isoformat(timespec="seconds"),
    }
    MODEL_CACHE[key] = payload
    return payload


def _send_inputs_to_device(inputs: Any, target_device: str) -> Any:
    if target_device == "cpu":
        return inputs
    try:
        return inputs.to(target_device)
    except Exception:
        return inputs


def _extract_model_device(model_payload: Dict[str, Any]) -> str:
    model = model_payload["model"]
    device = model_payload.get("device", "cuda")
    try:
        return str(next(model.parameters()).device)
    except Exception:
        return device


def _run_model_on_image(model_payload: Dict[str, Any], image: Any, prompt: str, max_new_tokens: int, temperature: float) -> str:
    torch = _import_torch()
    model = model_payload["model"]
    processor = model_payload["processor"]
    target_device = _extract_model_device(model_payload)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    try:
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
    except Exception:
        try:
            text = processor.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            text = prompt
        inputs = processor(images=image, text=text, return_tensors="pt")

    inputs = _send_inputs_to_device(inputs, target_device)
    gen_kwargs: Dict[str, Any] = {"max_new_tokens": int(max_new_tokens)}
    if temperature and float(temperature) > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = float(temperature)
    else:
        gen_kwargs["do_sample"] = False

    with torch.inference_mode():
        generated = model.generate(**inputs, **gen_kwargs)

    try:
        input_ids = inputs.get("input_ids") if isinstance(inputs, dict) else inputs.input_ids
        trimmed = []
        for in_ids, out_ids in zip(input_ids, generated):
            trimmed.append(out_ids[len(in_ids):])
        generated = trimmed
    except Exception:
        pass

    try:
        text = processor.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    except Exception:
        text = str(generated)
    return text.strip()


def _parse_jsonish_response(raw: str) -> Dict[str, Any]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return {"text": "", "markdown": "", "warnings": ["empty_response"], "raw": raw}
    cleaned_no_fence = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned_no_fence = re.sub(r"\s*```$", "", cleaned_no_fence).strip()
    try:
        data = json.loads(cleaned_no_fence)
        if isinstance(data, dict):
            return {
                "text": str(data.get("text", data.get("markdown", cleaned))).strip(),
                "markdown": str(data.get("markdown", data.get("text", cleaned))).strip(),
                "warnings": data.get("warnings", []),
                "raw": raw,
            }
    except Exception:
        pass
    return {"text": cleaned, "markdown": cleaned, "warnings": [], "raw": raw}


class QianfanOCR_HealthCheck:
    """Simple node to verify the custom node package was really loaded."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"show_paths": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "check"
    CATEGORY = "Qianfan OCR"
    DESCRIPTION = "Verifica se o pacote ComfyUI-QianfanOCR foi carregado."

    def check(self, show_paths: bool):
        info = {
            "ok": True,
            "package": "ComfyUI-QianfanOCR",
            "version": "0.2",
            "message": "Custom node carregado pelo ComfyUI.",
        }
        if show_paths:
            info.update({
                "cwd": str(_comfy_root()),
                "input_dir": str(_input_dir()),
                "output_dir": str(_output_dir()),
                "expected_inbox": str(_input_dir() / "qianfan_ocr_inbox"),
            })
        return (json.dumps(info, ensure_ascii=False, indent=2),)


class QianfanOCR_DocumentInputs:
    """Collect input documents/images from a folder and/or manual paths."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "input_dir": ("STRING", {"default": "input/qianfan_ocr_inbox", "multiline": False}),
                "file_globs": ("STRING", {"default": "*.pdf;*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff", "multiline": False}),
                "recursive": ("BOOLEAN", {"default": True}),
                "sort_files": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "extra_paths": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_paths",)
    FUNCTION = "collect"
    CATEGORY = "Qianfan OCR"
    DESCRIPTION = "Procura PDFs/imagens numa pasta e devolve uma lista JSON de caminhos."

    @classmethod
    def IS_CHANGED(cls, input_dir: str, file_globs: str, recursive: bool, sort_files: bool, extra_paths: str = ""):
        """Make ComfyUI notice new files in the inbox without having to alter a widget."""
        try:
            base = _resolve_path(input_dir)
            if not base.exists():
                return f"missing:{base}:{time.time()}"
            patterns = [p.strip() for p in str(file_globs or "").split(";") if p.strip()]
            found: List[Tuple[str, float, int]] = []
            for pattern in patterns:
                search_pattern = str(base / ("**" if recursive else "") / pattern) if recursive else str(base / pattern)
                for f in glob.glob(search_pattern, recursive=bool(recursive)):
                    p = Path(f)
                    if p.is_file():
                        st = p.stat()
                        found.append((str(p.resolve()), st.st_mtime, st.st_size))
            return json.dumps(sorted(found), ensure_ascii=False)
        except Exception as exc:
            return f"error:{exc}:{time.time()}"

    def collect(self, input_dir: str, file_globs: str, recursive: bool, sort_files: bool, extra_paths: str = ""):
        files: List[str] = []
        base = _resolve_path(input_dir)
        patterns = [p.strip() for p in str(file_globs or "").split(";") if p.strip()]

        if base.exists() and base.is_dir():
            for pattern in patterns:
                search_pattern = str(base / ("**" if recursive else "") / pattern) if recursive else str(base / pattern)
                files.extend(glob.glob(search_pattern, recursive=bool(recursive)))

        for raw in _parse_paths_string(extra_paths):
            p = _resolve_path(raw)
            if p.exists() and p.is_file():
                files.append(str(p))

        normalized: List[str] = []
        seen = set()
        for item in files:
            p = Path(item).resolve()
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            s = str(p)
            if s not in seen:
                seen.add(s)
                normalized.append(s)
        if sort_files:
            normalized.sort(key=lambda x: x.lower())

        return (json.dumps(normalized, ensure_ascii=False, indent=2),)


class QianfanOCR_LoadModel:
    """Load baidu/Qianfan-OCR into ComfyUI's Python process."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_id": ("STRING", {"default": "baidu/Qianfan-OCR", "multiline": False}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "dtype": (["auto", "float16", "bfloat16", "float32"], {"default": "auto"}),
                "quantization": (["none", "8bit", "4bit"], {"default": "none"}),
                "trust_remote_code": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("QIANFAN_OCR_MODEL", "STRING")
    RETURN_NAMES = ("model", "model_info_json")
    FUNCTION = "load"
    CATEGORY = "Qianfan OCR"
    DESCRIPTION = "Carrega baidu/Qianfan-OCR via Hugging Face Transformers dentro do ComfyUI."

    def load(self, model_id: str, device: str, dtype: str, quantization: str, trust_remote_code: bool):
        payload = _load_qianfan_model(model_id, device, dtype, quantization, trust_remote_code)
        info = {
            "model_id": payload.get("model_id"),
            "device": payload.get("device"),
            "dtype": payload.get("dtype"),
            "quantization": payload.get("quantization"),
            "loaded_at": payload.get("loaded_at"),
        }
        return (payload, json.dumps(info, ensure_ascii=False, indent=2))


class QianfanOCR_Run:
    """Run OCR over file paths and/or incoming ComfyUI IMAGE tensors."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QIANFAN_OCR_MODEL",),
                "file_paths": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "mode": (["markdown", "plain_text", "json", "html"], {"default": "markdown"}),
                "pdf_dpi": ("INT", {"default": 180, "min": 72, "max": 400, "step": 12}),
                "max_pages_per_document": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
                "max_image_side": ("INT", {"default": 1600, "min": 0, "max": 4096, "step": 64}),
                "max_new_tokens": ("INT", {"default": 2048, "min": 128, "max": 16384, "step": 128}),
                "temperature": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "continue_on_error": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "image": ("IMAGE",),
                "custom_prompt": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("pages_json", "text_total", "markdown_total", "page_images")
    FUNCTION = "run"
    CATEGORY = "Qianfan OCR"
    DESCRIPTION = "Executa OCR página a página e consolida JSON/texto/Markdown."

    def run(
        self,
        model: Dict[str, Any],
        file_paths: str,
        mode: str,
        pdf_dpi: int,
        max_pages_per_document: int,
        max_image_side: int,
        max_new_tokens: int,
        temperature: float,
        continue_on_error: bool,
        image: Any = None,
        custom_prompt: str = "",
    ):
        started = time.time()
        paths = _parse_paths_string(file_paths)
        prompt = _choose_prompt(mode, custom_prompt)
        documents: Dict[str, Dict[str, Any]] = {}
        all_page_records: List[Dict[str, Any]] = []
        preview_images: List[Any] = []

        def add_record(item: PageItem, record: Dict[str, Any]):
            source = item.source
            if source not in documents:
                documents[source] = {
                    "source": source,
                    "kind": item.kind,
                    "pages": [],
                    "text_total": "",
                    "markdown_total": "",
                }
            documents[source]["pages"].append(record)
            documents[source]["text_total"] += ("\n\n" if documents[source]["text_total"] else "") + str(record.get("text", ""))
            documents[source]["markdown_total"] += ("\n\n" if documents[source]["markdown_total"] else "") + str(record.get("markdown", record.get("text", "")))
            all_page_records.append(record)

        page_items: List[PageItem] = []
        try:
            for item in _iter_file_pages(paths, int(pdf_dpi), int(max_image_side), int(max_pages_per_document)):
                page_items.append(item)
        except Exception as exc:
            if not continue_on_error:
                raise
            source = "file_loading"
            documents[source] = {
                "source": source,
                "kind": "error",
                "pages": [{"page": 0, "text": "", "markdown": "", "warnings": [], "error": str(exc)}],
                "text_total": "",
                "markdown_total": "",
            }

        for idx, pil_img in enumerate(_tensor_to_pil_batch(image, int(max_image_side)), start=1):
            page_items.append(PageItem(
                source="comfyui_image_input",
                document_index=999999,
                page_index=idx,
                page_label=f"comfyui_image_input#page={idx}",
                image=pil_img,
                kind="comfyui_image",
            ))

        if not page_items:
            result = {
                "documents": [],
                "summary": {
                    "pages_processed": 0,
                    "elapsed_seconds": round(time.time() - started, 3),
                    "warning": "Nenhum arquivo/imagem encontrado para OCR.",
                },
            }
            return (json.dumps(result, ensure_ascii=False, indent=2), "", "", _pil_to_tensor([]))

        for n, item in enumerate(page_items, start=1):
            try:
                print(f"[QianfanOCR] Processando {n}/{len(page_items)}: {item.page_label}")
                raw = _run_model_on_image(model, item.image, prompt, int(max_new_tokens), float(temperature))
                parsed = _parse_jsonish_response(raw) if mode == "json" else {"text": raw, "markdown": raw, "warnings": [], "raw": raw}
                record = {
                    "page": item.page_index,
                    "page_label": item.page_label,
                    "source": item.source,
                    "kind": item.kind,
                    "text": parsed.get("text", ""),
                    "markdown": parsed.get("markdown", parsed.get("text", "")),
                    "warnings": parsed.get("warnings", []),
                    "error": None,
                }
            except Exception as exc:
                print(f"[QianfanOCR] Erro em {item.page_label}: {exc}")
                traceback.print_exc()
                if not continue_on_error:
                    raise
                record = {
                    "page": item.page_index,
                    "page_label": item.page_label,
                    "source": item.source,
                    "kind": item.kind,
                    "text": "",
                    "markdown": "",
                    "warnings": [],
                    "error": str(exc),
                }
            add_record(item, record)
            if len(preview_images) < 16:
                preview_images.append(_resize_pil(item.image, 1024))

            try:
                torch = _import_torch()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        docs_list = list(documents.values())
        text_total = "\n\n".join([doc.get("text_total", "") for doc in docs_list if doc.get("text_total")])
        markdown_total = "\n\n---\n\n".join([doc.get("markdown_total", "") for doc in docs_list if doc.get("markdown_total")])
        result = {
            "documents": docs_list,
            "summary": {
                "pages_processed": len(all_page_records),
                "documents_processed": len(docs_list),
                "elapsed_seconds": round(time.time() - started, 3),
                "mode": mode,
                "pdf_dpi": int(pdf_dpi),
                "max_image_side": int(max_image_side),
                "max_new_tokens": int(max_new_tokens),
            },
        }
        return (
            json.dumps(result, ensure_ascii=False, indent=2),
            text_total,
            markdown_total,
            _pil_to_tensor(preview_images),
        )


class QianfanOCR_SaveResult:
    """Save OCR outputs to the ComfyUI output folder."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pages_json": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "text_total": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "markdown_total": ("STRING", {"default": "", "multiline": True, "forceInput": True}),
                "output_subdir": ("STRING", {"default": "qianfan_ocr", "multiline": False}),
                "file_prefix": ("STRING", {"default": "ocr", "multiline": False}),
                "save_per_page_files": ("BOOLEAN", {"default": True}),
                "overwrite": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("output_dir", "pages_json_path", "text_path", "markdown_path")
    FUNCTION = "save"
    CATEGORY = "Qianfan OCR"
    DESCRIPTION = "Salva pages.json, total.txt, total.md e arquivos por página."
    OUTPUT_NODE = True

    def save(
        self,
        pages_json: str,
        text_total: str,
        markdown_total: str,
        output_subdir: str,
        file_prefix: str,
        save_per_page_files: bool,
        overwrite: bool,
    ):
        output_root = _output_dir().resolve()
        raw_subdir = str(output_subdir or "qianfan_ocr").replace("\\", "/").strip().strip("/")
        subdir_parts = [
            _safe_slug(part, "")
            for part in raw_subdir.split("/")
            if part.strip() and part not in {".", ".."}
        ]
        subdir_parts = [part for part in subdir_parts if part]
        if not subdir_parts:
            subdir_parts = ["qianfan_ocr"]
        base = output_root.joinpath(*subdir_parts).resolve()
        try:
            base.relative_to(output_root)
        except Exception as exc:
            raise ValueError("output_subdir precisa ficar dentro da pasta output do ComfyUI") from exc

        prefix = _safe_slug(file_prefix or "ocr", "ocr")
        if overwrite:
            out_dir = base
        else:
            out_dir = base / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_dir.mkdir(parents=True, exist_ok=True)

        pages_path = out_dir / f"{prefix}_pages.json"
        text_path = out_dir / f"{prefix}_total.txt"
        md_path = out_dir / f"{prefix}_total.md"

        pages_path.write_text(pages_json or "{}", encoding="utf-8")
        text_path.write_text(text_total or "", encoding="utf-8")
        md_path.write_text(markdown_total or "", encoding="utf-8")

        saved_files = [pages_path, text_path, md_path]

        if save_per_page_files:
            try:
                data = json.loads(pages_json or "{}")
                pages_dir = out_dir / "pages"
                pages_dir.mkdir(parents=True, exist_ok=True)
                for d_i, doc in enumerate(data.get("documents", []), start=1):
                    doc_slug = _safe_slug(doc.get("source", f"document_{d_i}"), f"document_{d_i}")
                    for page in doc.get("pages", []):
                        page_num = int(page.get("page", 0) or 0)
                        page_prefix = f"{d_i:03d}_{doc_slug}_p{page_num:04d}"
                        page_md_path = pages_dir / f"{page_prefix}.md"
                        page_txt_path = pages_dir / f"{page_prefix}.txt"
                        page_md_path.write_text(str(page.get("markdown", "")), encoding="utf-8")
                        page_txt_path.write_text(str(page.get("text", "")), encoding="utf-8")
                        saved_files.extend([page_md_path, page_txt_path])
            except Exception as exc:
                print(f"[QianfanOCR] Não consegui salvar arquivos por página: {exc}")

        output_root = _output_dir().resolve()

        def view_entry(path: Path) -> Dict[str, str]:
            try:
                relative = path.resolve().relative_to(output_root)
                subfolder = relative.parent.as_posix()
                if subfolder == ".":
                    subfolder = ""
                return {"filename": relative.name, "subfolder": subfolder, "type": "output"}
            except Exception:
                return {"filename": path.name, "subfolder": str(output_subdir or "qianfan_ocr").strip().strip("/"), "type": "output"}

        files = [view_entry(path) for path in saved_files]
        return {
            "ui": {
                "files": files,
                "text": [
                    f"QianfanOCR salvou {len(files)} arquivo(s) em {out_dir}",
                ],
            },
            "result": (str(out_dir), str(pages_path), str(text_path), str(md_path)),
        }


class QianfanOCR_UnloadModel:
    """Clear cached Qianfan OCR models from ComfyUI memory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clear_all_cached_models": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("status",)
    FUNCTION = "unload"
    CATEGORY = "Qianfan OCR"
    DESCRIPTION = "Remove o modelo do cache interno e limpa memória CUDA quando possível."

    def unload(self, clear_all_cached_models: bool):
        count = len(MODEL_CACHE)
        if clear_all_cached_models:
            MODEL_CACHE.clear()
            gc.collect()
            try:
                torch = _import_torch()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            return (f"QianfanOCR: {count} modelo(s) removido(s) do cache.",)
        return (f"QianfanOCR: nenhum modelo removido. Cache atual: {count} modelo(s).",)


NODE_CLASS_MAPPINGS = {
    "QianfanOCR_HealthCheck": QianfanOCR_HealthCheck,
    "QianfanOCR_DocumentInputs": QianfanOCR_DocumentInputs,
    "QianfanOCR_LoadModel": QianfanOCR_LoadModel,
    "QianfanOCR_Run": QianfanOCR_Run,
    "QianfanOCR_SaveResult": QianfanOCR_SaveResult,
    "QianfanOCR_UnloadModel": QianfanOCR_UnloadModel,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QianfanOCR_HealthCheck": "Qianfan OCR - Health Check",
    "QianfanOCR_DocumentInputs": "Qianfan OCR - Document Inputs",
    "QianfanOCR_LoadModel": "Qianfan OCR - Load Model",
    "QianfanOCR_Run": "Qianfan OCR - Run OCR",
    "QianfanOCR_SaveResult": "Qianfan OCR - Save Result",
    "QianfanOCR_UnloadModel": "Qianfan OCR - Unload Model",
}


