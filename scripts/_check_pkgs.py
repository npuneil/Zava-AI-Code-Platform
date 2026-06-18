import importlib
for m in ('openvino','openvino_genai','faster_whisper','librosa','soundfile','numpy','PIL'):
    try:
        mod = importlib.import_module(m)
        print(f"{m}: {getattr(mod, '__version__', '?')}")
    except Exception as e:
        print(f"{m}: MISSING ({e.__class__.__name__}: {e})")
