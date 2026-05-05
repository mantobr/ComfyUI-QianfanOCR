# ComfyUI-QianfanOCR

Custom node para rodar `baidu/Qianfan-OCR` **dentro do próprio ComfyUI**, usando a fila normal do ComfyUI.

Não usa FastAPI, não exige vLLM, não abre porta e não precisa de Docker.

## O que ele faz

- Aceita PDF, PNG, JPG, JPEG, WEBP, BMP, TIF e TIFF.
- TIFF multipágina é tratado como várias páginas.
- PDF é convertido internamente para imagens usando PyMuPDF.
- Processa página por página.
- Retorna:
  - `pages_json`
  - `text_total`
  - `markdown_total`
  - preview das páginas como `IMAGE`
- Salva:
  - `ocr_pages.json`
  - `ocr_total.txt`
  - `ocr_total.md`
  - arquivos `.txt` e `.md` por página.

## Instalação

Copie a pasta para:

```text
ComfyUI/custom_nodes/ComfyUI-QianfanOCR
```

A estrutura precisa ficar assim:

```text
ComfyUI/custom_nodes/ComfyUI-QianfanOCR/__init__.py
ComfyUI/custom_nodes/ComfyUI-QianfanOCR/nodes.py
ComfyUI/custom_nodes/ComfyUI-QianfanOCR/requirements.txt
```

Não deixe assim:

```text
ComfyUI/custom_nodes/ComfyUI-QianfanOCR/ComfyUI-QianfanOCR/nodes.py
```

Depois instale as dependências com o Python do próprio ComfyUI.

### Windows portable

Execute dentro da pasta do node:

```bat
install_windows_portable.bat
```

Ou manualmente, a partir da raiz do ComfyUI portable:

```bat
python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-QianfanOCR\requirements.txt
```

### Linux

```bash
./install_linux.sh
```

Ou manualmente:

```bash
python -m pip install -r ComfyUI/custom_nodes/ComfyUI-QianfanOCR/requirements.txt
```

## Se o workflow aparecer com `UNKNOWN` e X vermelho

Isso significa que o ComfyUI **não carregou o custom node**. O JSON foi importado, mas o ComfyUI não achou as classes Python.

Verifique:

1. A pasta está no local certo?
2. Reiniciou o ComfyUI depois de copiar?
3. Instalou as dependências no Python correto do ComfyUI?
4. O console do ComfyUI mostra algum erro com `[ComfyUI-QianfanOCR]`?

## Pasta de entrada

Por padrão, coloque documentos aqui:

```text
ComfyUI/input/qianfan_ocr_inbox
```

O node procura:

```text
*.pdf;*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.tif;*.tiff
```

## Configuração sugerida para RTX 2070 8GB

No primeiro teste, use:

```text
dtype: float16
quantization: none ou 8bit
pdf_dpi: 150 ou 180
max_pages_per_document: 1 ou 3 para teste inicial
max_image_side: 1280 ou 1600
max_new_tokens: 1024 ou 2048
```

Se der falta de memória, teste `quantization: 8bit` ou `4bit`, desde que `bitsandbytes` esteja disponível no seu ambiente.

## Nodes incluídos

- `QianfanOCR_HealthCheck`
- `QianfanOCR_DocumentInputs`
- `QianfanOCR_LoadModel`
- `QianfanOCR_Run`
- `QianfanOCR_SaveResult`
- `QianfanOCR_UnloadModel`
