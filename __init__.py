try:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
except Exception as e:
    # Keep ComfyUI console error explicit. If this file fails, the workflow will show red/missing nodes.
    print(f"[ComfyUI-QianfanOCR] Falha ao importar nodes.py: {e}")
    raise

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
