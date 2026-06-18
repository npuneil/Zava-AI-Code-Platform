"""Download the OpenVINO models the demo needs for live inference.

Idempotent. Re-running is a no-op if the snapshot already exists.
We pin only the files we actually need so the download stays small:
- *.xml / *.bin (OpenVINO IR)
- tokenizer / config / processor json
- preprocessor for vision
"""
import os, sys, time
from huggingface_hub import snapshot_download

MODELS = [
    ("OpenVINO/Phi-3.5-vision-instruct-int4-ov", [
        "*.xml", "*.bin", "*.json", "*.txt", "tokenizer*", "added_tokens.json",
        "special_tokens_map.json", "generation_config.json", "preprocessor_config.json",
        "openvino_*.xml", "openvino_*.bin",
    ]),
    ("OpenVINO/whisper-base-fp16-ov", [
        "*.xml", "*.bin", "*.json", "*.txt", "tokenizer*",
        "openvino_*.xml", "openvino_*.bin",
    ]),
]

def main():
    for repo, patterns in MODELS:
        print(f"\n=== {repo} ===")
        t0 = time.time()
        try:
            path = snapshot_download(repo_id=repo, allow_patterns=patterns, max_workers=4)
            sz = 0
            for r, _, fs in os.walk(path):
                for f in fs:
                    sz += os.path.getsize(os.path.join(r, f))
            print(f"  -> {path}  ({sz/1024/1024:.1f} MB, {time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"  FAILED: {e}")
            return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
