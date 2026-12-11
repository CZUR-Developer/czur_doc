"""Batch the local OvisOCR3 example, retaining raw output and restart metadata."""
import argparse
import json
import time
from pathlib import Path
from PIL import Image
from vllm import LLM, SamplingParams


def clean(text):
    text = '\n\n'.join(b for b in text.strip().split('\n\n') if not b.strip().startswith('<img src="images/bbox_'))
    n = len(text)
    if n >= 8000:
        for unit in range(1, min(200, n - 1) + 1):
            if text[-1] != text[-1-unit]:
                continue
            matched, idx = 1, n - 2
            while idx >= unit and text[idx] == text[idx-unit]:
                matched += 1
                idx -= 1
            total = matched + unit
            if total // unit >= 5 and total >= 100:
                return text[:n-total+unit] + text[n-total%unit:]
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=8)
    a = p.parse_args()
    if not a.input.is_dir():
        p.error(f'input directory does not exist: {a.input}')
    if a.batch_size < 1:
        p.error('--batch-size must be a positive integer')
    weights = Path(__file__).resolve().parent / 'weights'
    for sub in ('markdown', 'raw', 'metadata'):
        (a.output / sub).mkdir(parents=True, exist_ok=True)
    # This runner intentionally uses one GPU and processes the complete input
    # directory. Select the physical device outside the script, for example
    # with CUDA_VISIBLE_DEVICES=0.
    files = sorted(f for f in a.input.iterdir() if f.suffix.lower() in {'.png','.jpg','.jpeg','.webp','.tif','.tiff','.bmp'})
    pending = [f for f in files if not (a.output/'metadata'/f'{f.stem}.json').exists()]
    config = dict(input=str(a.input.resolve()), weights=str(weights), total=len(files), pending=len(pending), gpu_count=1, prompt='document_markdown', max_tokens=16384, temperature=0, min_pixels=448*448, max_pixels=2880*2880)
    (a.output/'config_0.json').write_text(json.dumps(config, indent=2))
    print(config, flush=True)
    # ``gdn_prefill_backend`` is only available in newer vLLM releases;
    # omit it so the batch runner also works with the preinstalled vLLM 0.11.x.
    model = LLM(model=str(weights), tensor_parallel_size=1, gpu_memory_utilization=0.8, limit_mm_per_prompt={'image':2}, max_model_len=32768, max_num_seqs=a.batch_size, trust_remote_code=True)
    tokenizer = model.get_tokenizer()
    prompt = tokenizer.apply_chat_template([{'role':'user','content':[{'type':'image'},{'type':'text','text':(weights/'prompts/document_markdown.txt').read_text()}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    params = SamplingParams(max_tokens=16384, temperature=0.0)
    started = time.time()
    for offset in range(0, len(pending), a.batch_size):
        batch = pending[offset:offset+a.batch_size]
        requests = []
        for f in batch:
            with Image.open(f) as im:
                rgb = im.convert('RGB')
            requests.append({'prompt':prompt,'multi_modal_data':{'image':[rgb]},'mm_processor_kwargs':{'images_kwargs':{'min_pixels':448*448,'max_pixels':2880*2880}}})
        outputs = model.generate(requests, params, use_tqdm=False)
        for f, result in zip(batch, outputs):
            out = result.outputs[0]
            (a.output/'raw'/f'{f.stem}.md').write_text(out.text, encoding='utf-8')
            (a.output/'markdown'/f'{f.stem}.md').write_text(clean(out.text), encoding='utf-8')
            meta = {'image':str(f.resolve()),'finish_reason':out.finish_reason,'output_tokens':len(out.token_ids)}
            target = a.output/'metadata'/f'{f.stem}.json'
            tmp = target.with_suffix('.tmp')
            tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
            tmp.replace(target)
        print(f'PROGRESS {offset+len(batch)}/{len(pending)} elapsed={time.time()-started:.1f}s', flush=True)
    print('COMPLETE', flush=True)

if __name__ == '__main__':
    main()
